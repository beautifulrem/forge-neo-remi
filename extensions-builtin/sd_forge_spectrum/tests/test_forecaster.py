import importlib.util
import pathlib
import sys
import unittest
import unittest.mock
from types import SimpleNamespace

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib_spectrum.forecaster import ChebyshevForecaster, SpectrumNode  # noqa: E402


class ForecasterTests(unittest.TestCase):
    def test_reconstructs_linear_feature_trend(self):
        forecaster = ChebyshevForecaster(degree=2, history_size=6, lam=1e-5, steps=12, weight=0.5)
        for step in range(6):
            forecaster.update(step, torch.full((1, 2, 2), float(step)))
        prediction = forecaster.predict(6)
        self.assertTrue(forecaster.ready)
        self.assertTrue(torch.allclose(prediction, torch.full_like(prediction, 6.0), atol=2e-2))

    def test_unregularized_fit_matches_float64_least_squares(self):
        # Regularization 0 is on the slider; at degree 8 the normal matrix's
        # condition number (~1e9) is beyond what a float32 solve resolves.
        torch.manual_seed(3)
        for degree, history in ((4, 6), (8, 10), (8, 16)):
            with self.subTest(degree=degree, history=history):
                forecaster = ChebyshevForecaster(degree=degree, history_size=history, lam=0.0, steps=30, weight=1.0)
                for step in range(0, 2 * history, 2):
                    forecaster.update(step, torch.randn(64) * 3.0)
                step = 2 * history

                taus = 2.0 * torch.tensor(forecaster.times, dtype=torch.float64) / 30 - 1.0
                design = forecaster._design(taus)
                query = forecaster._design(torch.tensor([2.0 * step / 30 - 1.0], dtype=torch.float64))
                features = torch.stack(forecaster.features).double()
                reference = (query @ torch.linalg.lstsq(design, features, driver="gelsd").solution).squeeze(0)

                prediction = forecaster.predict(step).double()
                self.assertLess(((prediction - reference).norm() / reference.norm()).item(), 1e-4)

    def test_blend_equals_explicit_taylor_and_chebyshev_mix(self):
        torch.manual_seed(0)
        features = [torch.randn(2, 3) for _ in range(5)]
        blended = ChebyshevForecaster(degree=2, history_size=5, lam=1e-3, steps=12, weight=0.3)
        chebyshev = ChebyshevForecaster(degree=2, history_size=5, lam=1e-3, steps=12, weight=1.0)
        for step, feature in zip((0, 1, 2, 4, 5), features, strict=True):
            blended.update(step, feature)
            chebyshev.update(step, feature)

        taylor = features[-1] + 2.0 * (features[-1] - features[-2])  # step 7, dt 1
        expected = 0.7 * taylor + 0.3 * chebyshev.predict(7)
        self.assertTrue(torch.allclose(blended.predict(7), expected, atol=1e-5))

    def test_branch_forecasts_are_written_into_one_batched_output(self):
        from lib_spectrum.forecaster import predict_branches

        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            generator = torch.Generator().manual_seed(1)
            forecasters = [ChebyshevForecaster(degree=2, history_size=5, lam=1e-3, steps=12, weight=weight) for weight in (0.3, 1.0)]
            histories = [[(torch.randn(1, 4, 3, generator=generator) * 8.0).to(dtype) for _ in range(5)] for _ in forecasters]
            for forecaster, history in zip(forecasters, histories, strict=True):
                for step, feature in zip((0, 1, 2, 4, 5), history, strict=True):
                    forecaster.update(step, feature)

            def reference(forecaster, dtype=dtype):
                # A float32 accumulator cast afterwards, as before the preallocated output.
                output = torch.empty(forecaster.shape, dtype=torch.float32)
                return forecaster.predict(7, out=output).to(dtype)

            batched = predict_branches(forecasters, 7)
            self.assertEqual((batched.shape, batched.dtype), ((2, 4, 3), dtype))
            self.assertTrue(torch.equal(batched, torch.cat([reference(forecaster) for forecaster in forecasters])))
            self.assertTrue(torch.equal(batched, torch.cat([forecaster.predict(7) for forecaster in forecasters])))

        out = torch.empty(1, 4, 3, dtype=torch.float16)
        self.assertIs(forecasters[0].predict(7, out=out), out)
        with self.assertRaises(ValueError):
            forecasters[0].predict(7, out=torch.empty(2, 4, 3, dtype=torch.float16))

    def test_shape_change_resets_history(self):
        forecaster = ChebyshevForecaster(degree=1, history_size=4, lam=0.1, steps=10, weight=0.5)
        forecaster.update(0, torch.zeros(1, 2))
        forecaster.update(1, torch.zeros(1, 3))
        self.assertEqual(len(forecaster.features), 1)
        self.assertEqual(forecaster.shape, (1, 3))

    def test_pc3_auxiliary_forward_bypasses_spectrum_state(self):
        class FakePatcher:
            def __init__(self):
                dit = SimpleNamespace(
                    final_layer=torch.nn.Identity(),
                    t_embedder=object(),
                    t_embedding_norm=object(),
                    unpatchify=object(),
                )
                self.model = SimpleNamespace(
                    diffusion_model=dit,
                    predictor=object(),
                )
                self.model_options = {}
                self.wrapper = None

            def clone(self):
                return self

            def set_model_unet_function_wrapper(self, wrapper):
                self.wrapper = wrapper

        process = SimpleNamespace(_anima_auxiliary_denoiser=True)
        patcher = SpectrumNode.patch(
            FakePatcher(),
            steps=10,
            weight=0.25,
            degree=1,
            lam=0.1,
            window_size=2,
            flex_window=0.0,
            warmup_steps=2,
            stop_caching_step=0.9,
            tail_actual_steps=1,
            history_size=3,
            schedule="Window",
            refresh_ratio=0.0,
            sea_beta=2.0,
            compat_policy="Conservative",
            verbose=False,
            sea_cache_dir="unused",
            sea_cache_context={},
            process=process,
        )
        sentinel = torch.tensor([123.0])

        result = patcher.wrapper(
            lambda *_args, **_kwargs: sentinel,
            {
                "input": torch.zeros(1),
                "timestep": torch.ones(1),
                "c": {},
            },
        )

        self.assertIs(result, sentinel)

    def test_non_anima_models_forecast_the_model_output(self):
        class FakePatcher:
            def __init__(self):
                self.model = SimpleNamespace(diffusion_model=torch.nn.Identity(), predictor=object())
                self.model_options = {}
                self.wrapper = None

            def clone(self):
                return self

            def set_model_unet_function_wrapper(self, wrapper):
                self.wrapper = wrapper

        patcher = SpectrumNode.patch(
            FakePatcher(),
            steps=8,
            weight=1.0,
            degree=1,
            lam=1e-6,
            window_size=2,
            flex_window=0.0,
            warmup_steps=3,
            stop_caching_step=1.0,
            tail_actual_steps=1,
            history_size=3,
            schedule="Window",
            refresh_ratio=0.0,
            sea_beta=2.0,
            compat_policy="Conservative",
            verbose=False,
            sea_cache_dir="unused",
            sea_cache_context={},
            process=SimpleNamespace(),
        )
        calls = []

        def model_function(x, timestep, **_kwargs):
            calls.append(float(timestep[0]))
            return torch.full_like(x, float(len(calls)))

        outputs = []
        for step in range(5):
            sigma = torch.tensor([1.0 - step * 0.1])
            outputs.append(
                patcher.wrapper(
                    model_function,
                    {"input": torch.zeros(1, 1), "timestep": sigma, "c": {}, "cond_or_uncond": [0]},
                )
            )

        self.assertEqual(len(calls), 4)
        self.assertTrue(torch.allclose(outputs[3], torch.full((1, 1), 4.0), atol=1e-3))

    def test_unconditional_branch_dropping_out_keeps_the_conditional_history(self):
        class FakePatcher:
            def __init__(self):
                self.model = SimpleNamespace(diffusion_model=torch.nn.Identity(), predictor=object())
                self.model_options = {}
                self.wrapper = None

            def clone(self):
                return self

            def set_model_unet_function_wrapper(self, wrapper):
                self.wrapper = wrapper

        def actual_calls(change_cond):
            patcher = SpectrumNode.patch(
                FakePatcher(), steps=10, weight=1.0, degree=1, lam=1e-6, window_size=2,
                flex_window=0.0, warmup_steps=3, stop_caching_step=1.0, tail_actual_steps=1,
                history_size=3, schedule="Window", refresh_ratio=0.0, sea_beta=2.0,
                compat_policy="Conservative", verbose=False, sea_cache_dir="unused",
                sea_cache_context={}, process=SimpleNamespace(),
            )
            calls = []

            def model_function(x, timestep, **_kwargs):
                calls.append(x.shape[0])
                return torch.full_like(x, float(len(calls)))

            cond, uncond = torch.ones(1, 4, 8), torch.zeros(1, 4, 8)
            for step in range(10):
                sigma = torch.tensor([1.0 - step * 0.1])
                if step < 3:  # CFG steps, then e.g. outside a limited CFG range
                    args = {"input": torch.zeros(2, 1), "c": {"c_crossattn": torch.cat([cond, uncond])}, "cond_or_uncond": [0, 1]}
                else:
                    args = {"input": torch.zeros(1, 1), "c": {"c_crossattn": cond + 1 if change_cond else cond}, "cond_or_uncond": [0]}
                patcher.wrapper(model_function, {**args, "timestep": sigma})
            return len(calls)

        self.assertLess(actual_calls(change_cond=False), actual_calls(change_cond=True))

    def test_wrappers_installed_earlier_in_the_pass_are_kept(self):
        class FakePatcher:
            def __init__(self, previous):
                self.model = SimpleNamespace(diffusion_model=torch.nn.Identity(), predictor=object())
                self.model_options = {"model_function_wrapper": previous}
                self.wrapper = None

            def clone(self):
                return self

            def set_model_unet_function_wrapper(self, wrapper):
                self.wrapper = wrapper

        calls = []

        def regional(model_function, args):
            calls.append("regional")
            return model_function(args["input"], args["timestep"], **args["c"])

        patcher = SpectrumNode.patch(
            FakePatcher(regional),
            steps=4,
            weight=1.0,
            degree=1,
            lam=0.1,
            window_size=2,
            flex_window=0.0,
            warmup_steps=1,
            stop_caching_step=1.0,
            tail_actual_steps=1,
            history_size=3,
            schedule="Window",
            refresh_ratio=0.0,
            sea_beta=2.0,
            compat_policy="Conservative",
            verbose=False,
            sea_cache_dir="unused",
            sea_cache_context={},
            process=SimpleNamespace(),
        )
        patcher.wrapper(
            lambda x, t, **c: x,
            {"input": torch.zeros(1, 1), "timestep": torch.ones(1), "c": {}, "cond_or_uncond": [0]},
        )

        self.assertEqual(calls, ["regional"])

    def test_strict_policy_leaves_the_model_unpatched(self):
        class FakePatcher:
            def __init__(self):
                self.model = SimpleNamespace(diffusion_model=torch.nn.Identity(), predictor=object())
                self.model_options = {}

            def clone(self):
                raise AssertionError("Strict never caches, so it must not patch")

        model = FakePatcher()
        patched = SpectrumNode.patch(
            model,
            steps=4,
            weight=1.0,
            degree=1,
            lam=0.1,
            window_size=2,
            flex_window=0.0,
            warmup_steps=1,
            stop_caching_step=1.0,
            tail_actual_steps=1,
            history_size=3,
            schedule="SEA (auto-calibrated)",
            refresh_ratio=0.0,
            sea_beta=2.0,
            compat_policy="Strict",
            verbose=False,
            sea_cache_dir="unused",
            sea_cache_context={},
            process=SimpleNamespace(),
        )

        self.assertIs(patched, model)
        self.assertEqual(model.model_options, {})

    def test_callable_force_flag_is_evaluated_per_step(self):
        class FakePatcher:
            def __init__(self):
                self.model = SimpleNamespace(diffusion_model=torch.nn.Identity(), predictor=object())
                self.model_options = {}
                self.wrapper = None

            def clone(self):
                return self

            def set_model_unet_function_wrapper(self, wrapper):
                self.wrapper = wrapper

        patcher = SpectrumNode.patch(
            FakePatcher(),
            steps=8,
            weight=1.0,
            degree=1,
            lam=1e-6,
            window_size=2,
            flex_window=0.0,
            warmup_steps=3,
            stop_caching_step=1.0,
            tail_actual_steps=1,
            history_size=3,
            schedule="Window",
            refresh_ratio=0.0,
            sea_beta=2.0,
            compat_policy="Legacy / fastest",
            verbose=False,
            sea_cache_dir="unused",
            sea_cache_context={},
            process=SimpleNamespace(),
        )
        calls = []

        def model_function(x, timestep, **_kwargs):
            calls.append(round(float(timestep[0]), 2))
            return torch.full_like(x, float(len(calls)))

        def run(force_actual):
            calls.clear()
            for step in range(5):
                options = {"forge_spectrum_force_actual": (force_actual,)}
                patcher.wrapper(
                    model_function,
                    {
                        "input": torch.zeros(1, 1),
                        "timestep": torch.tensor([1.0 - step * 0.1]),
                        "c": {"transformer_options": options},
                        "cond_or_uncond": [0],
                    },
                )
            return list(calls)

        self.assertEqual(len(run(lambda sigma: False)), 4)  # step 3 served from cache
        self.assertEqual(len(run(lambda sigma: sigma > 0.65)), 5)  # step 3 (sigma 0.7) forced

        def run_steps(force_actual, count):
            calls.clear()
            for step in range(count):
                patcher.wrapper(
                    model_function,
                    {
                        "input": torch.zeros(1, 1),
                        "timestep": torch.tensor([1.0 - step * 0.1]),
                        "c": {"transformer_options": {"forge_spectrum_force_actual": (force_actual,)}},
                        "cond_or_uncond": [0],
                    },
                )
            return len(calls)

        # Steps 3-4 are forced; step 5 must rebuild history instead of
        # extrapolating from steps 0-2 across the forced window.
        self.assertEqual(run_steps(lambda sigma: 0.55 < sigma < 0.75, 6), 6)

    def test_stop_caching_step_matches_upstream_rounding(self):
        class FakePatcher:
            def __init__(self):
                self.model = SimpleNamespace(diffusion_model=torch.nn.Identity(), predictor=object())
                self.model_options = {}

            def clone(self):
                return self

            def set_model_unet_function_wrapper(self, wrapper):
                pass

        def state_for(steps, stop, tail=0):
            process = SimpleNamespace()
            SpectrumNode.patch(
                FakePatcher(), steps=steps, weight=0.5, degree=1, lam=0.1, window_size=2,
                flex_window=0.0, warmup_steps=2, stop_caching_step=stop, tail_actual_steps=tail,
                history_size=3, schedule="Window", refresh_ratio=0.0, sea_beta=2.0,
                compat_policy="Conservative", verbose=False, sea_cache_dir="unused",
                sea_cache_context={}, process=process,
            )
            (state,) = process._spectrum_states
            return state

        # Upstream runs actual from step int(steps * stop) on
        self.assertEqual((state_for(25, 0.9).tail_actual_steps, state_for(25, 0.9).stop_at), (3, 22))
        self.assertEqual(state_for(10, 0.7).tail_actual_steps, 3)  # 7.000000000000001
        self.assertEqual(state_for(90, 0.7).tail_actual_steps, 27)  # 62.99999999999999
        self.assertEqual(state_for(20, 1.0).tail_actual_steps, 0)
        self.assertEqual(state_for(25, 0.9, tail=5).tail_actual_steps, 5)  # the safer value wins


def _fast_forward_module():
    name = "sd_forge_spectrum_test_fast_forward"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name("test_fast_forward.py"))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


def run_anima_pass(steps=8, warmup=3, tail=2):
    """A Conservative Spectrum pass over a tiny real Anima DiT (CFG batch):
    per step, whether the feature capture was armed, the features the
    forecasters keep and their steps, and the denoised output."""
    fast_forward = _fast_forward_module()
    _anima_predictor = fast_forward._anima_predictor
    _tiny_anima = fast_forward._tiny_anima

    dit, generator = _tiny_anima()
    predictor = _anima_predictor()

    class FakePatcher:
        def __init__(self):
            self.model = SimpleNamespace(diffusion_model=dit, predictor=predictor)
            self.model_options = {}
            self.wrapper = None

        def clone(self):
            return self

        def set_model_unet_function_wrapper(self, wrapper):
            self.wrapper = wrapper

    process = SimpleNamespace()
    patcher = SpectrumNode.patch(
        FakePatcher(), steps=steps, weight=1.0, degree=1, lam=1e-6, window_size=2,
        flex_window=0.0, warmup_steps=warmup, stop_caching_step=1.0, tail_actual_steps=tail,
        history_size=3, schedule="Window", refresh_ratio=0.0, sea_beta=2.0,
        compat_policy="Conservative", verbose=False, sea_cache_dir="unused",
        sea_cache_context={}, process=process,
    )
    (state,) = process._spectrum_states
    x = torch.randn(2, 4, 1, 16, 12, generator=generator)
    context = torch.randn(2, 7, 64, generator=generator)
    armed, kept, kept_steps, outputs = [], [], [], []

    def model_function(x, sigma, c_crossattn, transformer_options=None, **_kwargs):
        armed.append(getattr(dit.final_layer._forge_spectrum_local, "state", None) is not None)
        xc = predictor.calculate_input(sigma, x)
        output = dit(xc, predictor.timestep(sigma).float(), context=c_crossattn, control=None, transformer_options={}).float()
        return predictor.calculate_denoised(sigma, output, x)

    with torch.inference_mode():
        for step in range(steps):
            calls = len(armed)
            sigma = torch.full((2,), 0.95 - 0.1 * step)
            args = {"input": x, "timestep": sigma, "c": {"c_crossattn": context, "transformer_options": {}}, "cond_or_uncond": [0, 1]}
            outputs.append(patcher.wrapper(model_function, args))
            if len(armed) == calls:
                armed.append(None)  # a cached step: no model call
            kept.append(sum(len(forecaster.features) for forecaster in state.forecasters.values()))
            kept_steps.append(sorted({time for forecaster in state.forecasters.values() for time in forecaster.times}))
    return state, armed, kept, kept_steps, outputs


class TailTests(unittest.TestCase):
    def test_no_feature_history_is_kept_once_forecasting_has_ended(self):
        state, armed, kept, kept_steps, _outputs = run_anima_pass()
        stop_at = state.stop_at
        self.assertEqual(stop_at, 6)
        cached = [step for step, flag in enumerate(armed) if flag is None]
        self.assertTrue(cached and max(cached) < stop_at, armed)
        # Only actual steps that a later forecast can still use are captured:
        # the last forecast is at stop_at - 1, so nothing from there on.
        for step, flag in enumerate(armed):
            if flag is not None:
                self.assertEqual(flag, step < stop_at - 1, (step, armed))
        for step in range(len(armed)):
            self.assertTrue(all(time < stop_at - 1 for time in kept_steps[step]), kept_steps)
            if step >= stop_at:
                self.assertEqual(kept[step], 0, kept)  # freed through the tail, VAE decode and Hires


class OptimizationScopeTests(unittest.TestCase):
    def test_magcache_observe_actual_batches_syncs_and_matches_l2_ratio(self):
        from lib_spectrum.modes import MagCacheTracker

        tracker = MagCacheTracker()
        prev = torch.randn(2, 4, 8)
        cur = prev + 0.1 * torch.randn(2, 4, 8)
        expected_ratio = (
            torch.linalg.vector_norm(cur.float() - prev.float()).item()
            / max(torch.linalg.vector_norm(prev.float()).item(), 1e-8)
        )

        orig_item = torch.Tensor.item
        orig_tolist = torch.Tensor.tolist
        item_calls = []
        tolist_calls = []

        def count_item(t):
            item_calls.append(tuple(t.shape))
            return orig_item(t)

        def count_tolist(t):
            tolist_calls.append(tuple(t.shape))
            return orig_tolist(t)

        with unittest.mock.patch.object(torch.Tensor, "item", count_item), unittest.mock.patch.object(torch.Tensor, "tolist", count_tolist):
            ratio = tracker.observe_actual(cur, prev)

        self.assertIsNotNone(ratio)
        self.assertAlmostEqual(ratio, expected_ratio, places=6)
        self.assertEqual(item_calls, [])
        self.assertEqual(tolist_calls, [(3,)])

    def test_acc_buf_preallocated_only_for_non_float32(self):
        from lib_spectrum.modes import MagCacheForecaster, TaylorSeerForecaster

        for cls, kwargs in (
            (ChebyshevForecaster, {"degree": 1, "history_size": 4, "lam": 1e-4, "steps": 10, "weight": 0.5}),
            (TaylorSeerForecaster, {"order": 1, "history_size": 3}),
            (MagCacheForecaster, {"decay": 0.95}),
        ):
            fp32 = cls(**kwargs)
            for step in range(3):
                fp32.update(step, torch.full((1, 4), float(step + 1), dtype=torch.float32))
            fp32.predict(3)
            self.assertIsNone(fp32._acc_buf)

            bf16 = cls(**kwargs)
            for step in range(3):
                bf16.update(step, torch.full((1, 4), float(step + 1), dtype=torch.bfloat16))
            first = bf16.predict(3)
            buf1 = bf16._acc_buf
            self.assertIsNotNone(buf1)
            self.assertEqual(buf1.dtype, torch.float32)
            second = bf16.predict(4)
            self.assertIs(bf16._acc_buf, buf1)
            self.assertEqual((first.dtype, second.dtype), (torch.bfloat16, torch.bfloat16))

    def test_call_samples_memoized_detects_inplace_mutation_in_inference_mode(self):
        from lib_spectrum.forecaster import SpectrumState, _call_samples_memoized

        state = SpectrumState(steps=10, window_size=2, flex_window=0.0, warmup_steps=1, tail_actual_steps=1, schedule="linear", sea_beta=0.0, sea_calibration=None, verbose=False)
        with torch.inference_mode():
            ctx = torch.ones((2, 4, 8), dtype=torch.float32)
            sigma = torch.tensor([0.5, 0.5])
            _, sig1 = _call_samples_memoized(state, sigma, {"c_crossattn": ctx}, [0, 1])
            ctx.mul_(5.0)
            _, sig2 = _call_samples_memoized(state, sigma, {"c_crossattn": ctx}, [0, 1])
        self.assertIsNotNone(sig1)
        self.assertIsNotNone(sig2)
        self.assertNotEqual(sig1, sig2)


if __name__ == "__main__":
    unittest.main()
