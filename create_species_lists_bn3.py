"""
@File   :   create_species_lists_bn3.py
@Date   :   14-12-202612:50
@License: See license fuile in the root of the repository
@Desc   : 

Copyright (c) Aki Härmä, DACS, Maastricht University, 2026.
"""

import pandas as pd
import birdnet

def find_bn32_name(text, nlist):
    w = [x for x in nlist if x.find(text)>-1]
    if w:
        return w[0]
    else:
        return None

def fix_scientific_name(text):
    rename = {"Bubulcus ibis": "Ardea ibis",
              "Kittacincla malabarica":"Copsychus malabaricus",
              "Burhinus oedicnemus oedicnemus":"Burhinus oedicnemus",
              "Anthropoides virgo":"Grus virgo",
              "Musophaga violacea":"Tauraco violaceus",
              "Pelecanus occidentalis carolinensis":"Pelecanus occidentalis",
              "Pycnonotus tricolor":"Pycnonotus barbatus",
              "Otidiphaps aruensis":"Otidiphaps nobilis"}
    try:
        return rename[text]
    except:
        return text

acoustic = birdnet.load("acoustic", "3.0", "onnx")
bn3_list = acoustic.species_list

aviaries = pd.read_excel("Aviaries.xlsx", index_col=0)
aviaries = aviaries[['Aviary', 'Common name', 'Scientific name',
       'Genders (male.female.unknown)', 'Total count',
       'preprocessed_new (separate by "and" if 2 recorders were used at the same time)',
       'preprocessed_new 2nd recording (separate by "and" if 2 recorders were used at the same time)',
       'Unnamed: 8', 'preprocessed data', 'preprocessed second recording']].copy().dropna(subset=["Scientific name"])

aviaries["Scientific name"] = aviaries["Scientific name"].apply(lambda x: fix_scientific_name(x.strip()))

aviaries["birdnet3_label"] = ""
avi_list = pd.DataFrame({"Scientific name":aviaries["Scientific name"].unique()}).dropna()
avi_list["birdnet3_name"] = avi_list["Scientific name"].apply(lambda x: find_bn32_name(x, bn3_list))
aviaries = pd.merge(aviaries, avi_list, on="Scientific name")
aviaries.to_excel("Aviaries.xlsx", index=False)

if __name__ == '__main__':
    print('Hello')
