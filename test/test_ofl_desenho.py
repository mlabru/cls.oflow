# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_desenho
testes unitários do desenho dos frames (paleta única para todos os backends)

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import pathlib

# numPy
import numpy as np

# pytest
import pytest

# model
import work.ofl_backend_comum as obc
import work.ofl_desenho as ode

# < fixtures >---------------------------------------------------------------------------

@pytest.fixture
def ft_radar():
    # (latitude, longitude, altitude, raio do mapa em km)
    return obc.GeometriaRadar(-30.0, -52.0, 200.0, 240.0)

# < testes >-----------------------------------------------------------------------------

def test_esconde_valores_baixos_nao_altera_o_original():
    lnp = np.array([[5., 10., 40.]])

    lnp_exibido = ode.esconde_valores_baixos(lnp)

    assert np.isnan(lnp_exibido[0, 0])
    assert [10., 40.] == lnp_exibido[0, 1:].tolist()
    assert 5. == lnp[0, 0]

# -------------------------------------------------------------------------------------
def test_salva_frames_grava_um_png_por_passo(ft_radar, tmp_path, monkeypatch):
    lnp_previsao = np.full((2, 10, 10), 30.0)
    ls_prefixo = str(tmp_path / "nowcast")
    llst_titulos = []

    lf_desenha_original = ode.desenha_campo

    def _desenha(fax, fnp, ft_caixa, fs_titulo):
        llst_titulos.append(fs_titulo)
        lf_desenha_original(fax, fnp, ft_caixa, fs_titulo)

    monkeypatch.setattr(ode, "desenha_campo", _desenha)

    ode.salva_frames_da_previsao(lnp_previsao, ft_radar, "teste", 10, ls_prefixo)

    assert pathlib.Path(f"{ls_prefixo}_01.png").exists()
    assert pathlib.Path(f"{ls_prefixo}_02.png").exists()
    assert ["Nowcast +10 min (Raio 240km) [teste]",
            "Nowcast +20 min (Raio 240km) [teste]"] == llst_titulos

# -------------------------------------------------------------------------------------
def test_desenha_campo_usa_paleta_e_escala_fixas(ft_radar):
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    lt_caixa = obc.calcula_caixa_geografica(ft_radar)
    lfigura = plt.figure()
    leixo = plt.axes(projection=ccrs.PlateCarree())

    try:
        ode.desenha_campo(leixo, np.full((4, 4), 50.0), lt_caixa, "t")

        limagem = leixo.get_images()[0]
        assert ode.CS_PALETA_CORES == limagem.get_cmap().name
        assert (ode.CF_DBZ_MIN_EXIBIDO, ode.CF_DBZ_MAX_EXIBIDO) == limagem.get_clim()

    finally:
        plt.close(lfigura)

# -------------------------------------------------------------------------------------
def test_backends_nao_desenham():
    # o desenho é responsabilidade do oflMain (paleta única): nenhum backend
    # importa matplotlib/cartopy nem o ofl_desenho
    lpth_work = pathlib.Path(ode.__file__).parent

    for ls_nome in ("ofl_opencv", "ofl_pysteps", "ofl_rainymotion", "ofl_backend_comum"):
        llst_imports = []

        for ls_linha in (lpth_work / f"{ls_nome}.py").read_text().splitlines():
            if ls_linha.startswith(("import ", "from ")):
                llst_imports.append(ls_linha)

        ls_imports = "\n".join(llst_imports)

        for ls_proibido in ("matplotlib", "cartopy", "ofl_desenho", "ofl_mapa",
                            "pysteps.visualization"):
            assert ls_proibido not in ls_imports, (ls_nome, ls_proibido)

# < the end >----------------------------------------------------------------------------
