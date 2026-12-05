"""Whole-frame comparison of four initializers at identical test cameras."""
from Part1.Evaluation.common import read_csv, render_plate

def generate(source,output):
    records=read_csv(source/'per_image_metrics.csv')
    methods={'colmap':'COLMAP','vggt':'VGGT','omega':'VGGT-Omega','da3':'DA3'}
    render_plate([r for r in records if r['stage']=='3000'],methods,output/'initialization_comparison.png')
