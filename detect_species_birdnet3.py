"""
@File  : test_birdnet3.py
@Date  : 12/13/26  9:52 AM
@License: See license file is in the root of the repository.
@Desc  :

Copyright (c) Aki Härmä, DACS, Maastricht University, 2026.
"""
import os
import pandas as pd
import birdnet

class BirdNetModel:
    def __init__(self, place="north Europe"):
        self.acoustic = birdnet.load("acoustic", "3.0", "onnx")
        if place=="north Europe":
            ne_species = pd.read_excel("./typical_north_european_animals_0.9.xlsx",
                                           index_col=0)
            self.local_species = ne_species[ne_species["subset"]==1]["bn3_name"].to_list()
        if place=="indoor":
            self.local_species = ["Homo sapiens_Human"]
        self.aviary_species = None
        self.all_species = self.local_species

    def set_aviary(self, species):
        self.aviary_species = species
        self.local_species = list(set(self.local_species) - set(self.aviary_species))
        self.all_species = list(set(self.local_species) | set(self.aviary_species))

    def detect_local(self, afile):
        result = self.acoustic.predict(afile, custom_species_list=self.local_species).to_dataframe()
        return result

    def detect_aviary(self, afile):
        result_aviary = self.acoustic.predict(afile, custom_species_list=self.aviary_species).to_dataframe()
        return result_aviary

    def detect_all(self, afile):
        result_aviary = self.acoustic.predict(afile, custom_species_list=self.all_species).to_dataframe()
        return result_aviary


def fix_filename(intext):
    text = intext.replace(os.sep, "/")
    return "fl_"+text.replace(os.sep, "/").split("fl_")[1]


#if __name__ == "__main__":
def process_bn3_aviary(meta_file, conf):
    aviary = conf["aviary"]
    dpath = conf["data_path"]
    mfile = f"{aviary}/{aviary}_meta.xlsx"
    av = pd.read_excel("Aviaries.xlsx")
    av = av.dropna(subset=["birdnet3_name"])
    aviary_species = av[av['preprocessed_new']==aviary]["birdnet3_name"].to_list()

    BNM = BirdNetModel(place="north Europe")
    BNM.set_aviary(aviary_species)

    meta = pd.read_excel(dpath+mfile)
    files = [dpath+x for x in meta["filename"].to_list()]
    all_det = BNM.detect_all(files)
    all_det["filename"] = all_det["index"].apply(lambda x: fix_filename(x))
    gall = all_det.groupby("filename")

    top_species = pd.DataFrame(columns=["species_name", "confidence", "filename"])
    c0 = 0
    for gname, dat in gall:
        try:
            top_species.loc[c0, "species_name"] = dat["species_name"].iloc[0]
            top_species.loc[c0, "confidence"] = dat["confidence"].iloc[0]
            top_species.loc[c0, "filename"] = dat["filename"].iloc[0]
            c0 += 1
        except:
            pass


if __name__ == '__main__':
    conf = {"data_path":"C:/Users/P70088732/Desktop/Data/zoodata/",
            "aviary":"fl_aachen_ibises_may2026"}




""" (Obsolete) function to call separately on sublists of species and merge """
def process_all_sub_lists(BNM, meta, files):
    local_det = BNM.detect_local(files)
    aviary_det = BNM.detect_aviary(files)
    all_det = BNM.detect_all(files)

    mmeta = meta.copy()
    for d in [local_det, aviary_det, all_det]:
        d["filename"] = d["input"].apply(lambda x: fix_filename(x))
        mmeta = pd.merge(mmeta, d[["species_name", "confidence", "filename"]], on="filename", how="outer")

    mmeta = mmeta.sort_values(by=["Unnamed: 0"], ascending=True).reset_index(drop=True)
    return mmeta
