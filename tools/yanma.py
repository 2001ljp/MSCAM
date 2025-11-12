import os
from collections import OrderedDict

import numpy as np
from PIL import Image


def scan_pairs(root, img_dir='images', msk_dir='masks'):
    img_path = os.path.join(root, img_dir)
    msk_path = os.path.join(root, msk_dir)
    imgs = set(os.path.splitext(f)[0] for f in os.listdir(img_path)
               if os.path.isfile(os.path.join(img_path, f)))
    msks = set(os.path.splitext(f)[0] for f in os.listdir(msk_path)
               if os.path.isfile(os.path.join(msk_path, f)))
    missing = imgs - msks
    extra = msks - imgs
    return img_path, msk_path, imgs, msks, missing, extra


def gather_palette(msk_path, basenames):
    # 全量扫描 RGB 掩码的唯一颜色
    colors = OrderedDict()
    for name in basenames:
        # 找到实际后缀
        cand = None
        for ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'):
            p = os.path.join(msk_path, name + ext)
            if os.path.isfile(p):
                cand = p
                break
        if cand is None:
            continue
        im = Image.open(cand)
        arr = np.array(im)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            # 取前三通道作为颜色键
            flat = arr[:, :, :3].reshape(-1, 3)
            uniq = np.unique(flat, axis=0)
            for rgb in uniq.tolist():
                key = tuple(int(x) for x in rgb)
                if key not in colors:
                    colors[key] = len(colors)
    return colors


def convert_mask_to_index(msk_file, color_to_idx, out_file=None):
    im = Image.open(msk_file)
    arr = np.array(im)

    # 已是单通道，直接保存为 L 模式
    if arr.ndim == 2:
        if out_file is not None and out_file != msk_file:
            Image.fromarray(arr.astype(np.uint8)).save(out_file)
        return False  # 未转换

    # RGBA/RGB 转索引
    if arr.ndim == 3 and arr.shape[2] >= 3:
        h, w = arr.shape[:2]
        out = np.zeros((h, w), dtype=np.uint8)
        rgb = arr[:, :, :3].reshape(-1, 3)
        rgb_tuples = [tuple(int(x) for x in c) for c in rgb]
        # 向量化映射
        # 如果出现未登记的新颜色，动态加入到映射（末尾）
        idx_map = {}
        for i, c in enumerate(color_to_idx.keys()):
            idx_map[c] = color_to_idx[c]
        for i, c in enumerate(rgb_tuples):
            if c not in idx_map:
                idx_map[c] = len(idx_map)
            # 写入平面索引
        # 将 idx_map 反查到数组（避免 Python 循环逐像素）
        # 构建颜色->索引字典到 numpy
        # 为了简洁这里用逐像素，数据量通常可接受；如需更快可做哈希表向量化
        out_flat = out.reshape(-1)
        for i, c in enumerate(rgb_tuples):
            out_flat[i] = idx_map[c] & 0xFF
        out = out_flat.reshape(h, w)
        # 保存
        if out_file is None:
            out_file = msk_file
        Image.fromarray(out.astype(np.uint8), mode='L').save(out_file)
        return True  # 已转换

    return False  # 未识别


def main():
    # 根目录按需修改
    root = r"D:\LJP_works\Image segmentation\AISOA118\Rice-Leaf-Disease-Segmentation-Dataset-Code-master\RICE\data"
    img_path, msk_path, imgs, msks, missing, extra = scan_pairs(root)
    print(f"images: {len(imgs)}, masks: {len(msks)}")
    print("missing masks:", len(missing))
    print("extra masks:", len(extra))

    # 1) 收集颜色字典（仅针对 RGB 掩码）
    color_dict = gather_palette(msk_path, msks)
    if len(color_dict) > 0:
        print(f"detected {len(color_dict)} unique mask colors")
        for k, v in list(color_dict.items())[:20]:
            print(f"  class {v}: color {k}")
        if len(color_dict) > 20:
            print("  ...")

    # 2) 将所有 HxWx3 掩码转换为单通道索引图（覆盖保存为 .png）
    converted = 0
    examined = 0
    for name in sorted(msks):
        examined += 1
        # 以现有后缀读取
        mfile = None
        for ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'):
            p = os.path.join(msk_path, name + ext)
            if os.path.isfile(p):
                mfile = p
                break
        if mfile is None:
            continue
        changed = convert_mask_to_index(mfile, color_dict, out_file=os.path.join(msk_path, name + '.png'))
        if changed:
            converted += 1

    print(f"checked masks: {examined}, converted RGB->index: {converted}")

    # 3) 额外检查图像与掩码尺寸一致性
    bad_size = []
    for name in sorted(imgs & msks):
        imgf = None
        mskf = None
        for ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'):
            p = os.path.join(img_path, name + ext)
            if os.path.isfile(p):
                imgf = p
                break
        for ext in ('.png',):
            p = os.path.join(msk_path, name + ext)
            if os.path.isfile(p):
                mskf = p
                break
        if imgf and mskf:
            ih, iw = Image.open(imgf).size[::-1]
            mh, mw = Image.open(mskf).size[::-1]
            if (ih, iw) != (mh, mw):
                bad_size.append((name, (ih, iw), (mh, mw)))
    if bad_size:
        print("size-mismatch pairs:", len(bad_size))
        for n, isz, msz in bad_size[:20]:
            print(f"  {n}: image={isz}, mask={msz}")
        if len(bad_size) > 20:
            print("  ...")
    else:
        print("all matched sizes between images and masks (by filename)")


if __name__ == "__main__":
    main()