# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

oflMakGIF

monta os GIFs animados a partir dos frames PNG gravados pelo oflMain.py: um GIF por
backend (<nome>_<backend>.gif) e o GIF montado (<nome>_mosaico.gif, com o painel de
persistência). Script fino: o código é o de cls_common.nowcast.nwc_makgif, o mesmo do
untMakGIF do 25.u-net.

$ python oflMakGIF.py -i ./saida -s ./out -f nowcast.gif [--idade-minima 0]

2026.nov  mlabru  código movido para cls_common.nowcast.nwc_makgif (o untMakGIF era uma
                  cópia); ganha o --idade-minima do untMakGIF
2026.nov  mlabru  painel de persistência; imports cls_common.*
2026.out  mlabru  gravação atômica; GIF montado com carimbo
2026.ago  mlabru  um GIF independente por subdiretório de backend
2025.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging
import sys

# GIFs (pacote comum cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_makgif as nmg

# -------------------------------------------------------------------------------------
# this is the bootstrap process

if "__main__" == __name__:
    # logger
    logging.basicConfig(level=logging.INFO)

    # run
    sys.exit(nmg.main())

# < the end >----------------------------------------------------------------------------
