"""
@File   :   test_zoo_embeddings.py
@Date   :   7-12-202613:34
@License: See license fuile in the root of the repository
@Desc   : 

Copyright (c) Aki Härmä, DACS, Maastricht University, 2026.
"""
import torch
fpath = "./embedded_zoo"

f = ["fl_antwerpen_village_weavers_april2026_meta.pt"]

dat = torch.load(f"{fpath}/{f[0]}", weights_only=False, map_location="cpu")
keys = list(dat.keys())


if __name__ == '__main__':
    print('Hello')
