# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_backends
os três backends de optical flow só calculam: o desenho é do oflMain, com
cls_common.nowcast.nwc_desenho (paleta única para todos os painéis)

2026.nov  mlabru  initial version (Linux/Python), trazido de test_ofl_desenho (o
                  ofl_desenho foi para cls_common.nowcast; este teste olha os
                  backends, que ficam aqui)
"""
# < imports >----------------------------------------------------------------------------

# python library
import pathlib

# pytest
import pytest

# < testes >-----------------------------------------------------------------------------

# diretório dos backends (apps/work)
CPTH_WORK = pathlib.Path(__file__).resolve().parents[1] / "apps" / "work"


@pytest.mark.parametrize("fs_nome", ["ofl_opencv", "ofl_pysteps", "ofl_rainymotion"])
def test_backends_nao_desenham(fs_nome):
    # nenhum backend importa matplotlib/cartopy nem o desenho/mapa comuns
    llst_imports = [ls_linha for ls_linha in (CPTH_WORK / f"{fs_nome}.py").read_text().splitlines()
                    if ls_linha.startswith(("import ", "from "))]
    ls_imports = "\n".join(llst_imports)

    for ls_proibido in ("matplotlib", "cartopy", "nwc_desenho", "nwc_mapa",
                        "pysteps.visualization"):
        assert ls_proibido not in ls_imports, (fs_nome, ls_proibido)

# < the end >----------------------------------------------------------------------------
