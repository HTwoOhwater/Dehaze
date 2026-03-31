# Copyright Niantic 2019. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the Monodepth2 licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.

from __future__ import absolute_import, division, print_function

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sys
import glob
import argparse
import numpy as np
import PIL.Image as pil
import matplotlib as mpl
import matplotlib.cm as cm

import torch
import ipdb
from torchvision import transforms, datasets

import networks
from layers import disp_to_depth
from utils import download_model_if_doesnt_exist
from scipy.signal import convolve2d
import skimage.filters.rank as sfr
from skimage.morphology import disk
from skimage.util import img_as_ubyte


def parse_args():
    parser = argparse.ArgumentParser(
        description='Simple testing funtion for Monodepthv2 models.')

    parser.add_argument('--image_path', type=str,
                        help='path to a test image or folder of images', required=True)
    parser.add_argument('--save_path', type=str,
                        help='path to save image or numpy', required=True)
    parser.add_argument('--model_name', type=str,
                        help='name of a pretrained model to use',
                        choices=[
                            "mono_640x192",
                            "stereo_640x192",
                            "mono+stereo_640x192",
                            "mono_no_pt_640x192",
                            "stereo_no_pt_640x192",
                            "mono+stereo_no_pt_640x192",
                            "mono_1024x320",
                            "stereo_1024x320",
                            "mono+stereo_1024x320"])
    parser.add_argument('--add_fog_method', type=str,
                        help='different methods',
                        choices=[
                            "mean",
                            "mean+min+max",
                            "mean+min+max+th"])
    parser.add_argument('--ext', type=str,
                        help='image extension to search for in folder', default="jpg")
    parser.add_argument("--no_cuda",
                        help='if set, disables CUDA',
                        action='store_true')

    return parser.parse_args()


def test_simple(args):
    """Function to predict for a single image or folder of images
    """
    assert args.model_name is not None, \
        "You must specify the --model_name parameter; see README.md for an example"

    if torch.cuda.is_available() and not args.no_cuda:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    download_model_if_doesnt_exist(args.model_name)
    model_path = os.path.join("models", args.model_name)
    print("-> Loading model from ", model_path)
    encoder_path = os.path.join(model_path, "encoder.pth")
    depth_decoder_path = os.path.join(model_path, "depth.pth")

    # LOADING PRETRAINED MODEL
    print("   Loading pretrained encoder")
    encoder = networks.ResnetEncoder(18, False)
    loaded_dict_enc = torch.load(encoder_path, map_location=device)

    # extract the height and width of image that this model was trained with
    feed_height = loaded_dict_enc['height']
    feed_width = loaded_dict_enc['width']
    filtered_dict_enc = {k: v for k, v in loaded_dict_enc.items() if k in encoder.state_dict()}
    encoder.load_state_dict(filtered_dict_enc)
    encoder.to(device)
    encoder.eval()

    print("   Loading pretrained decoder")
    depth_decoder = networks.DepthDecoder(
        num_ch_enc=encoder.num_ch_enc, scales=range(4))

    loaded_dict = torch.load(depth_decoder_path, map_location=device)
    depth_decoder.load_state_dict(loaded_dict)

    depth_decoder.to(device)
    depth_decoder.eval()

    # FINDING INPUT IMAGES
    if os.path.isfile(args.image_path):
        # Only testing on a single image
        paths = [args.image_path]
        output_directory = args.save_path
    elif os.path.isdir(args.image_path):
        paths = glob.glob(os.path.join(args.image_path, '*/*.{}'.format(args.ext)))
        output_directory = args.save_path
    else:
        raise Exception("Can not find args.image_path: {}".format(args.image_path))

    # Ensure split folders exist before writing synthesized fog images.
    for split_name in ["train", "val", "test"]:
        os.makedirs(os.path.join(output_directory, split_name), exist_ok=True)
    depth_directory = os.path.join(output_directory, "depth")
    os.makedirs(depth_directory, exist_ok=True)

    print("-> Predicting on {:d} test images".format(len(paths)))

    train_id = 0
    val_id = 0
    test_id = 0
    train_arr = np.random.choice(len(paths) * 10, int(len(paths) * 10 * 0.7), replace=False)
    val_arr = train_arr[int(len(paths) * 10 * 0.6):]
    train_arr = train_arr[:int(len(paths) * 10 * 0.6)]

    img_path_train = []
    label_train = []
    img_path_val = []
    label_val = []
    img_path_test = []
    label_test = []

    # PREDICTING ON EACH IMAGE IN TURN
    with torch.no_grad():
        for idx, image_path in enumerate(paths):
            # import ipdb;
            # ipdb.set_trace()

            if image_path.endswith(("_disp.jpg", "_fog.jpg", "smooth.jpg", ".npy")):
                # don't try to predict disparity for a disparity image!
                continue

            # Load image and preprocess
            input_image = pil.open(image_path).convert('RGB')
            input_image_tosave = np.array(input_image)
            original_width, original_height = input_image.size
            input_image = input_image.resize((feed_width, feed_height), pil.LANCZOS)
            input_image = transforms.ToTensor()(input_image).unsqueeze(0)

            # PREDICTION
            input_image = input_image.to(device)
            features = encoder(input_image)
            outputs = depth_decoder(features)

            disp = outputs[("disp", 0)]
            disp_resized = torch.nn.functional.interpolate(
                disp, (original_height, original_width), mode="bilinear", align_corners=False)

            deep_scale = 100
            output_name = os.path.splitext(os.path.basename(image_path))[0]
            # Saving colormapped depth image
            disp_resized_np = disp_resized.squeeze().cpu().numpy()
            _, depth_resized_np = disp_to_depth(disp_resized_np, 0.1, deep_scale)
            depth_npy_path = os.path.join(depth_directory, "{}_depth.npy".format(output_name))
            np.save(depth_npy_path, depth_resized_np)
            depth_norm = (depth_resized_np - depth_resized_np.min()) / (
                depth_resized_np.max() - depth_resized_np.min() + 1e-8)
            depth_u8 = (depth_norm * 255).astype(np.uint8)
            depth_colored = mpl.colormaps['magma'](depth_u8)[:, :, :3]
            depth_colored = (depth_colored * 255).astype(np.uint8)
            depth_png_path = os.path.join(depth_directory, "{}_depth.png".format(output_name))
            pil.fromarray(depth_colored).save(depth_png_path)

            vmax = np.percentile(disp_resized_np, 95)
            vmin = disp_resized_np.min()
            normalizer = mpl.colors.Normalize(vmin, vmax=vmax)
            # mapper = cm.ScalarMappable(norm=normalizer, cmap='magma')
            # colormapped_im = (mapper.to_rgba(disp_resized_np)[:, :, :3] * 255).astype(np.uint8)

            # im = pil.fromarray(colormapped_im)

            # name_dest_im = os.path.join(output_directory, "{}_des{}_disp.jpg".format(output_name,deep_scale))
            # im.save(name_dest_im)

            # print("   Processed {:d} of {:d} images - saved prediction to {}".format(idx + 1, len(paths), name_dest_im))

            # Saving smooth_colormapped depth image
            w_max = 128
            w_min = 128
            w_mean = 96

            if args.add_fog_method == 'mean+min+max':
                print('add min_max filter')
                # min_max_smooth
                disp_resized_np = sfr.maximum(disp_resized_np, disk(w_max)) / 255
                disp_resized_np = disp_resized_np.astype(np.float32)
                disp_resized_np = sfr.minimum(disp_resized_np, disk(w_min)) / 255
                disp_resized_np = disp_resized_np.astype(np.float32)

            if args.add_fog_method == 'mean+min+max+th':
                print('add th filter')
                # min_max_smooth
                disp_resized_np_max = sfr.maximum(disp_resized_np, disk(w_max)) / 255
                disp_resized_np_max = disp_resized_np_max.astype(np.float32)
                th = np.percentile(disp_resized_np, 15)
                for i in range(0, original_height):
                    for j in range(0, original_width):
                        if disp_resized_np[i][j] < th:
                            disp_resized_np_max[i][j] = disp_resized_np[i][j]
                disp_resized_np = sfr.minimum(disp_resized_np_max, disk(w_min)) / 255
                disp_resized_np = disp_resized_np.astype(np.float32)

            # mean
            sigma = 1
            window_mean = np.ones((w_mean, w_mean))
            window_mean /= np.sum(window_mean)
            disp_resized_np_smooth = convolve2d(disp_resized_np, window_mean, mode="same", boundary="symm")
            vmax = np.percentile(disp_resized_np_smooth, 95)

            # Saving fog image
            deep_scale = 100
            disp_test_level, depth_resized_np_smooth = disp_to_depth(disp_resized_np_smooth, 0.1, deep_scale)
            scale_max = depth_resized_np_smooth.max()
            scale_min = depth_resized_np_smooth.min()
            depth_resized_np_smooth = ((depth_resized_np_smooth - scale_min) / (scale_max - scale_min)) * (
                        10 - 0.1) + 0.1

            betas = [0, 0.05, 0.13, 0.21, 0.29, 0.37, 0.45, 0.53, 0.61, 0.69]
            alphs = [70]
            J = input_image_tosave
            I = np.empty_like(J)
            # import ipdb;
            # ipdb.set_trace()
            for alph in alphs:
                for b in range(0, 10):
                    beta = betas[b]
                    t = np.exp(-beta * depth_resized_np_smooth)
                    A = np.percentile(J, alph)
                    I[:, :, 0] = J[:, :, 0] * t + A * (1 - t)
                    I[:, :, 1] = J[:, :, 1] * t + A * (1 - t)
                    I[:, :, 2] = J[:, :, 2] * t + A * (1 - t)
                    fog_im = pil.fromarray(I)

                    if idx * 10 + b in train_arr:
                        save_path = os.path.join(output_directory, "train/" + "{}.jpg".format(train_id))
                        img_path_train.append(image_path)
                        label_train.append(int(b))
                        train_id = train_id + 1

                    elif idx * 10 + b in val_arr:
                        save_path = os.path.join(output_directory, "val/" + "{}.jpg".format(val_id))
                        img_path_val.append(image_path)
                        label_val.append(int(b))
                        val_id = val_id + 1

                    else:
                        save_path = os.path.join(output_directory, "test/" + "{}.jpg".format(test_id))
                        img_path_test.append(image_path)
                        label_test.append(int(b))
                        test_id = test_id + 1
                    fog_im.save(save_path)
                print("   Processed {:d} of {:d} images ".format(idx, len(paths)))

    names = locals()
    for name in ["train", "val", "test"]:
        label_savepath = os.path.join(output_directory, "{}/{}_label.npy".format(name, name))
        path_savepath = os.path.join(output_directory, "{}/{}_path.npy".format(name, name))
        img_path = np.array(names['img_path_' + name])
        label = np.array(names['label_' + name])
        np.save(label_savepath, label)
        print(" saved label_{}.npy".format(name))
        np.save(path_savepath, img_path)
        print(" saved img_path_{}.npy".format(name))

    print('-> Done!')


if __name__ == '__main__':
    args = parse_args()
    test_simple(args)
