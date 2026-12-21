# -*- coding: utf-8 -*-
"""
Created on Sat Jun 28 13:18:04 2025

@author: Issa Onishi
"""

# ==================== Import Modules ====================
from rdkit.Chem import Descriptors, AllChem, MACCSkeys
from mordred import Calculator, descriptors
from tqdm import tqdm
import traceback
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ==================== RDKit 2D Descriptors ====================
def rdkit_descriptor_calculator(mol, missingVal=None):
    "Calculate RDKit 2D descriptors for a single molecule"
    res = {}
    for nm, fn in Descriptors._descList:
        try:
            val = fn(mol)
        except Exception:
            traceback.print_exc()
            val = missingVal
        res[nm] = val
    return res


def rdkit_descriptors_batch(mols, missingVal=None):
    """Calculate RDKit 2D descriptors for a list of molecules with tqdm"""
    return [rdkit_descriptor_calculator(m, missingVal) for m in tqdm(mols, desc="RDKit descriptors")]


# ==================== Mordred 2D Descriptors ====================
mordred_calc_2d = Calculator(descriptors, ignore_3D=True)

def mordred_2d_descriptor_calculator(mol, missingVal=None):
    "Calculate Mordred 2D descriptors for a single molecule"
    try:
        result = mordred_calc_2d(mol)
        desc = result.asdict()
    except Exception:
        traceback.print_exc()
        desc = {}
    return desc


def mordred_2d_descriptors_batch(mols, missingVal=None):
    "Calculate Mordred 2D descriptors for a list of molecules with tqdm"
    return [mordred_2d_descriptor_calculator(m, missingVal) for m in tqdm(mols, desc="Mordred 2D descriptors")]


# ==================== MACCS Keys ====================
def maccs_keys_descriptor_calculator(mol, missingVal=None):
    "Calculate MACCS keys (167 bits) for a single molecule"
    try:
        fp = MACCSkeys.GenMACCSKeys(mol)
        res = {f'MACCS_{i}': int(bit) for i, bit in enumerate(fp)}
    except Exception:
        traceback.print_exc()
        res = {f'MACCS_{i}': missingVal for i in range(167)}
    return res


def maccs_keys_descriptors_batch(mols, missingVal=None):
    "Calculate MACCS keys for a list of molecules with tqdm"
    return [maccs_keys_descriptor_calculator(m, missingVal) for m in tqdm(mols, desc="MACCS Keys")]


# ==================== Morgan Fingerprints ====================
def ecfp_descriptor_calculator(mol, radius=2, nBits=2048, missingVal=None):
    "Calculate Morgan (ECFP) fingerprint for a single molecule"
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=nBits)
        res = {f'ECFP{radius}_{i}': int(bit) for i, bit in enumerate(fp)}
    except Exception:
        traceback.print_exc()
        res = {f'ECFP{radius}_{i}': missingVal for i in range(nBits)}
    return res


def ecfp_descriptors_batch(mols, radius=2, nBits=2048, missingVal=None, desc="ECFP"):
    "Calculate Morgan (ECFP) fingerprint for a list of molecules with tqdm"
    return [ecfp_descriptor_calculator(m, radius, nBits, missingVal) for m in tqdm(mols, desc=desc)]


# ==================== Mordred 3D Descriptors ====================
mordred_calc_3d = Calculator(descriptors, ignore_3D=False)

def mordred_3d_descriptor_calculator(mol, missingVal=None):
    "Calculate Mordred 3D descriptors for a single molecule"
    try:
        result = mordred_calc_3d(mol)
        desc = result.asdict()
    except Exception:
        traceback.print_exc()
        desc = {}
    return desc


def mordred_3d_descriptors_batch(mols, missingVal=None):
    "Calculate Mordred 3D descriptors for a list of molecules with tqdm"
    return [mordred_3d_descriptor_calculator(m, missingVal) for m in tqdm(mols, desc="Mordred 3D descriptors")]
