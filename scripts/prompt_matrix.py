import logging
import math
from dataclasses import replace

import modules.scripts as scripts
from backend.logging import setup_logger
from modules import images
from modules.processing import OutputImageMeta, ensure_image_meta, fix_seed, process_images
from modules.shared import opts
from remi import ui

logger = logging.getLogger("PromptMatrix")
setup_logger(logger)


class PromptMatrix(scripts.Script):
    # Visual order differs from the argument order (the margin sits with the toggles)
    param_order = ("put_at_start", "different_seeds", "prompt_type", "variations_delimiter", "margin_size")

    def title(self):
        return "Prompt Matrix"

    def params(self, is_img2img):
        return ui.Row(
            ui.Column(
                ui.Toggle("put_at_start", False, label="Put the variable parts at the start of prompt"),
                ui.Toggle("different_seeds", False, label="Use different seeds for each image"),
                ui.Slider("margin_size", 0, 256, 0, 2, label="Grid Margins (px)"),
            ),
            ui.Column(
                ui.Choice("prompt_type", ("positive", "negative"), "positive", style="radio", label="Prompt"),
                ui.Choice("variations_delimiter", ("comma", "space"), "comma", style="radio", label="Joining Char."),
            ),
        )

    def run(self, p, put_at_start: bool, different_seeds: bool, prompt_type: str, variations_delimiter: str, margin_size: int):
        fix_seed(p)

        assert prompt_type in ("positive", "negative")
        assert variations_delimiter in ("comma", "space")

        prompt = p.prompt if prompt_type == "positive" else p.negative_prompt
        original_prompt = prompt[0] if isinstance(prompt, list) else prompt
        positive_prompt = p.prompt[0] if isinstance(p.prompt, list) else p.prompt

        delimiter = ", " if variations_delimiter == "comma" else " "

        all_prompts = []
        prompt_matrix_parts = original_prompt.split("|")
        combination_count = 2 ** (len(prompt_matrix_parts) - 1)
        for combination_num in range(combination_count):
            selected_prompts = [text.strip().strip(",") for n, text in enumerate(prompt_matrix_parts[1:]) if combination_num & (1 << n)]

            if put_at_start:
                selected_prompts = selected_prompts + [prompt_matrix_parts[0]]
            else:
                selected_prompts = [prompt_matrix_parts[0]] + selected_prompts

            all_prompts.append(delimiter.join(selected_prompts))

        if p.batch_size > 1:
            logger.warning("Enforcing Batch Size of 1")
            p.batch_size = 1

        p.n_iter = math.ceil(len(all_prompts) / p.batch_size)
        p.do_not_save_grid = True

        logger.info(f"Creating {len(all_prompts)} images in {p.n_iter} batches")

        if prompt_type == "positive":
            p.prompt = all_prompts
        else:
            p.negative_prompt = all_prompts

        p.prompt_for_display = positive_prompt
        p.seed = [p.seed + (i if different_seeds else 0) for i in range(len(all_prompts))]

        processed = process_images(p)
        processed.image_meta = ensure_image_meta(processed)
        cells = [image for image, meta in zip(processed.images, processed.image_meta, strict=True) if meta.kind == "sample"]
        rows = 1 << ((len(prompt_matrix_parts) - 1) // 2)
        cols = combination_count // rows
        complete_layout = len(cells) == combination_count
        annotatable_partial = bool(opts.save_incomplete_images) and rows * (cols - 1) < len(cells) < combination_count
        # An interrupt between batches can leave only finished samples. The
        # annotations still require a matching grid shape, with no masks.
        if not cells or not (complete_layout or annotatable_partial):
            return processed

        grid = images.image_grid(cells, p.batch_size, rows=rows)
        grid = images.draw_prompt_matrix(grid, cells[0].width, cells[0].height, prompt_matrix_parts, margin_size)

        grid_text = processed.infotexts[0] if processed.infotexts else processed.info
        grid_meta = OutputImageMeta.composite(grid, processed.image_meta, infotext=grid_text, batch_size=p.batch_size)
        if not complete_layout:
            grid_meta = replace(grid_meta, complete=False)
        processed.images.insert(0, grid)
        processed.index_of_first_image = 1
        processed.infotexts.insert(0, grid_text)
        processed.image_meta.insert(0, grid_meta)

        if opts.grid_save and (grid_meta.complete or opts.save_incomplete_images):
            images.save_image(processed.images[0], p.outpath_grids, "prompt_matrix", extension=opts.grid_format, prompt=original_prompt, seed=processed.seed, grid=True, p=p)

        return processed
