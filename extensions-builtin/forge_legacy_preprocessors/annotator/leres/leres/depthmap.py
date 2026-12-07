# Author: thygate
# https://github.com/thygate/stable-diffusion-webui-depthmap-script

import gc
from operator import getitem

import cv2
import numpy as np
import torch
from torchvision.transforms import transforms

from modules import devices
from modules.shared import opts

whole_size_threshold = 1600  # R_max from the paper
pix2pixsize = 1024


def scale_torch(img):
    """Scale image and convert to float32 torch tensor ``[C, H, W]``."""
    if len(img.shape) == 2:
        img = img[np.newaxis, :, :]
    if img.shape[2] == 3:
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
        )
        return transform(img.astype(np.float32))
    return torch.from_numpy(img.astype(np.float32))


def estimateleres(img, model, w, h):
    rgb_c = img[:, :, ::-1].copy()
    img_torch = scale_torch(cv2.resize(rgb_c, (w, h)))[None, :, :, :]
    with torch.no_grad():
        prediction = model.depth_model(img_torch.to(devices.get_device_for("controlnet")))
    prediction = prediction.squeeze().cpu().numpy()
    return cv2.resize(prediction, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)


def generatemask(size):
    mask = np.zeros(size, dtype=np.float32)
    sigma = int(size[0] / 16)
    k_size = int(2 * np.ceil(2 * sigma) + 1)
    y0, x0 = int(0.15 * size[0]), int(0.15 * size[1])
    mask[y0 : size[0] - y0, x0 : size[1] - x0] = 1
    mask = cv2.GaussianBlur(mask, (k_size, k_size), sigma)
    return ((mask - mask.min()) / (mask.max() - mask.min())).astype(np.float32)


def resizewithpool(img, size):
    n = int(np.floor(img.shape[0] / size))
    h, w = img.shape[:2]
    pad_h, pad_w = (-h) % n, (-w) % n
    if pad_h or pad_w:
        pad = [(0, pad_h), (0, pad_w)] + [(0, 0)] * (img.ndim - 2)
        img = np.pad(img, pad, mode="constant", constant_values=0)
    return img.reshape((img.shape[0] // n, n, img.shape[1] // n, n) + img.shape[2:]).max(axis=(1, 3))


def rgb2gray(rgb):
    return np.dot(rgb[..., :3], [0.2989, 0.5870, 0.1140])


def calculateprocessingres(img, basesize, confidence=0.1, scale_threshold=3, whole_size_threshold=3000):
    """Compute R_x optimal resolution and patch_scale K (Boosting Monocular Depth §5–6)."""
    speed_scale = 32
    image_dim = int(min(img.shape[0:2]))

    gray = rgb2gray(img)
    grad = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)) + np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    grad = cv2.resize(grad, (image_dim, image_dim), cv2.INTER_AREA)

    m, M = grad.min(), grad.max()
    middle = m + (0.4 * (M - m))
    grad[grad < middle] = 0
    grad[grad >= middle] = 1

    kernel = np.ones((int(basesize / speed_scale), int(basesize / speed_scale)), float)
    kernel2 = np.ones((int(basesize / (4 * speed_scale)), int(basesize / (4 * speed_scale))), float)
    threshold = min(whole_size_threshold, scale_threshold * max(img.shape[:2]))

    outputsize_scale = basesize / speed_scale
    for p_size in range(int(basesize / speed_scale), int(threshold / speed_scale), int(basesize / (2 * speed_scale))):
        grad_resized = cv2.resize(resizewithpool(grad, p_size), (p_size, p_size), cv2.INTER_NEAREST)
        grad_resized[grad_resized >= 0.5] = 1
        grad_resized[grad_resized < 0.5] = 0
        if (1 - cv2.dilate(grad_resized, kernel, iterations=1)).mean() > confidence:
            break
        outputsize_scale = p_size

    patch_scale = cv2.dilate(grad_resized, kernel2, iterations=1).mean()
    return int(outputsize_scale * speed_scale), patch_scale


def _run_pix2pix(pix2pixmodel, est_a, est_b, normalize=False):
    pix2pixmodel.set_input(est_a, est_b)
    pix2pixmodel.test()
    pred = (pix2pixmodel.get_current_visuals()["fake_B"] + 1) / 2
    if normalize:
        pred = (pred - torch.min(pred)) / (torch.max(pred) - torch.min(pred))
    return pred.squeeze().cpu().numpy()


def doubleestimate(img, size1, size2, pix2pixsize, model, net_type, pix2pixmodel):
    est1 = cv2.resize(estimateleres(img, model, size1, size1), (pix2pixsize, pix2pixsize), interpolation=cv2.INTER_CUBIC)
    est2 = cv2.resize(estimateleres(img, model, size2, size2), (pix2pixsize, pix2pixsize), interpolation=cv2.INTER_CUBIC)
    return _run_pix2pix(pix2pixmodel, est1, est2, normalize=True)


def singleestimate(img, msize, model, net_type):
    return estimateleres(img, model, msize, msize)


def applyGridpatch(blsize, stride, img, box):
    patch_bound_list = {}
    counter = 0
    for k in range(blsize, img.shape[1] - blsize, stride):
        for j in range(blsize, img.shape[0] - blsize, stride):
            patch_bound = [box[0] + k - blsize, box[1] + j - blsize, 2 * blsize, 2 * blsize]
            patch_bound_list[str(counter)] = {"rect": patch_bound, "size": patch_bound[2]}
            counter += 1
    return patch_bound_list


def generatepatchs(img, base_size):
    img_gray = rgb2gray(img)
    whole_grad = np.abs(cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)) + np.abs(
        cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    )
    whole_grad[whole_grad < whole_grad[whole_grad > 0].mean()] = 0
    gf = whole_grad.sum() / len(whole_grad.reshape(-1))
    grad_integral_image = cv2.integral(whole_grad)

    blsize = int(round(base_size / 2))
    stride = int(round(blsize * 0.75))
    patch_bound_list = applyGridpatch(blsize, stride, img, [0, 0, 0, 0])
    print("Selecting patches ...")
    patch_bound_list = adaptiveselection(grad_integral_image, patch_bound_list, gf)
    return sorted(patch_bound_list.items(), key=lambda x: getitem(x[1], "size"), reverse=True)


def getGF_fromintegral(integralimage, rect):
    x1, x2 = rect[1], rect[1] + rect[3]
    y1, y2 = rect[0], rect[0] + rect[2]
    return integralimage[x2, y2] - integralimage[x1, y2] - integralimage[x2, y1] + integralimage[x1, y1]


def adaptiveselection(integral_grad, patch_bound_list, gf):
    patchlist = {}
    count = 0
    height, width = integral_grad.shape
    search_step = int(32 / factor)

    for c in range(len(patch_bound_list)):
        bbox = patch_bound_list[str(c)]["rect"]
        if getGF_fromintegral(integral_grad, bbox) / (bbox[2] * bbox[3]) >= gf:
            bbox_test = bbox.copy()
            while True:
                bbox_test[0] -= int(search_step / 2)
                bbox_test[1] -= int(search_step / 2)
                bbox_test[2] += search_step
                bbox_test[3] += search_step
                if (
                    bbox_test[0] < 0
                    or bbox_test[1] < 0
                    or bbox_test[1] + bbox_test[3] >= height
                    or bbox_test[0] + bbox_test[2] >= width
                ):
                    break
                if getGF_fromintegral(integral_grad, bbox_test) / (bbox_test[2] * bbox_test[3]) < gf:
                    break
                bbox = bbox_test.copy()
            patchlist[str(count)] = {"rect": bbox, "size": bbox[2]}
            count += 1
    return patchlist


def impatch(image, rect):
    w1, h1 = rect[0], rect[1]
    return image[h1 : h1 + rect[3], w1 : w1 + rect[2]]


class ImageandPatchs:
    def __init__(self, root_dir, name, patchsinfo, rgb_image, scale=1):
        self.root_dir = root_dir
        self.patchsinfo = self.patchs = patchsinfo
        self.name = name
        self.scale = scale
        self.rgb_image = cv2.resize(
            rgb_image,
            (round(rgb_image.shape[1] * scale), round(rgb_image.shape[0] * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
        self.do_have_estimate = False
        self.estimation_updated_image = None
        self.estimation_base_image = None

    def __len__(self):
        return len(self.patchs)

    def set_base_estimate(self, est):
        self.estimation_base_image = est
        if self.estimation_updated_image is not None:
            self.do_have_estimate = True

    def set_updated_estimate(self, est):
        self.estimation_updated_image = est
        if self.estimation_base_image is not None:
            self.do_have_estimate = True

    def __getitem__(self, index):
        patch_id = int(self.patchs[index][0])
        rect = np.round(np.array(self.patchs[index][1]["rect"]) * self.scale).astype("int")
        msize = round(self.patchs[index][1]["size"] * self.scale)
        item = {"patch_rgb": impatch(self.rgb_image, rect), "rect": rect, "size": msize, "id": patch_id}
        if self.do_have_estimate:
            item["patch_whole_estimate_base"] = impatch(self.estimation_base_image, rect)
            item["patch_whole_estimate_updated"] = impatch(self.estimation_updated_image, rect)
        return item


def estimateboost(img, model, model_type, pix2pixmodel, max_res=512):
    global whole_size_threshold, factor

    if hasattr(opts, "depthmap_script_boost_rmax"):
        whole_size_threshold = opts.depthmap_script_boost_rmax

    net_receptive_field_size = 448
    patch_netsize = 2 * net_receptive_field_size

    gc.collect()
    devices.torch_gc()

    mask_org = generatemask((3000, 3000))
    mask = mask_org.copy()
    input_resolution = img.shape

    whole_image_optimal_size, patch_scale = calculateprocessingres(
        img, net_receptive_field_size, 0.2, 3, whole_size_threshold
    )
    whole_estimate = doubleestimate(
        img, net_receptive_field_size, whole_image_optimal_size, pix2pixsize, model, model_type, pix2pixmodel
    )
    factor = max(min(1, 4 * patch_scale * whole_image_optimal_size / whole_size_threshold), 0.2)

    if max_res < whole_image_optimal_size:
        return cv2.resize(whole_estimate, (input_resolution[1], input_resolution[0]), interpolation=cv2.INTER_CUBIC)

    if img.shape[0] > img.shape[1]:
        a = 2 * whole_image_optimal_size
        b = round(2 * whole_image_optimal_size * img.shape[1] / img.shape[0])
    else:
        a = round(2 * whole_image_optimal_size * img.shape[0] / img.shape[1])
        b = 2 * whole_image_optimal_size
    b = int(round(b / factor))
    a = int(round(a / factor))

    img = cv2.resize(img, (b, a), interpolation=cv2.INTER_CUBIC)
    patchset = generatepatchs(img, net_receptive_field_size * 2)
    mergein_scale = input_resolution[0] / img.shape[0]

    imageandpatchs = ImageandPatchs("", "", patchset, img, mergein_scale)
    whole_estimate_resized = cv2.resize(
        whole_estimate,
        (round(img.shape[1] * mergein_scale), round(img.shape[0] * mergein_scale)),
        interpolation=cv2.INTER_CUBIC,
    )
    imageandpatchs.set_base_estimate(whole_estimate_resized.copy())
    imageandpatchs.set_updated_estimate(whole_estimate_resized.copy())

    print("Resulting depthmap resolution will be :", whole_estimate_resized.shape[:2])
    print("Patches to process: " + str(len(imageandpatchs)))

    for patch_ind in range(len(imageandpatchs)):
        patch = imageandpatchs[patch_ind]
        patch_rgb = patch["patch_rgb"]
        patch_whole_estimate_base = patch["patch_whole_estimate_base"]
        rect = patch["rect"]
        org_size = patch_whole_estimate_base.shape
        print("\t Processing patch", patch_ind, "/", len(imageandpatchs) - 1, "|", rect)

        patch_estimation = doubleestimate(
            patch_rgb, net_receptive_field_size, patch_netsize, pix2pixsize, model, model_type, pix2pixmodel
        )
        patch_estimation = cv2.resize(patch_estimation, (pix2pixsize, pix2pixsize), interpolation=cv2.INTER_CUBIC)
        patch_whole_estimate_base = cv2.resize(
            patch_whole_estimate_base, (pix2pixsize, pix2pixsize), interpolation=cv2.INTER_CUBIC
        )

        mapped = _run_pix2pix(pix2pixmodel, patch_whole_estimate_base, patch_estimation)
        p_coef = np.polyfit(mapped.reshape(-1), patch_whole_estimate_base.reshape(-1), deg=1)
        merged = cv2.resize(
            np.polyval(p_coef, mapped.reshape(-1)).reshape(mapped.shape),
            (org_size[1], org_size[0]),
            interpolation=cv2.INTER_CUBIC,
        )

        w1, h1 = rect[0], rect[1]
        w2, h2 = w1 + rect[2], h1 + rect[3]
        if mask.shape != org_size:
            mask = cv2.resize(mask_org, (org_size[1], org_size[0]), interpolation=cv2.INTER_LINEAR)

        tobemergedto = imageandpatchs.estimation_updated_image
        tobemergedto[h1:h2, w1:w2] = np.multiply(tobemergedto[h1:h2, w1:w2], 1 - mask) + np.multiply(merged, mask)
        imageandpatchs.set_updated_estimate(tobemergedto)

    return cv2.resize(
        imageandpatchs.estimation_updated_image, (input_resolution[1], input_resolution[0]), interpolation=cv2.INTER_CUBIC
    )
