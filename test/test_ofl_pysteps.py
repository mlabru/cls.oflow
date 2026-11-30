# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_pysteps
testes unitários de ofl_pysteps.gera_nowcast -- espelha test_ofl_opencv.py
para permitir comparação entre backends. Módulo inteiro pulado se a
biblioteca 'pysteps' não estiver instalada neste ambiente.

2026.ago  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# pytest
import pytest

pytest.importorskip("pysteps")

# numPy
import numpy as np

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_backend_comum as obc

# model
import work.ofl_pysteps as nc

# < fixtures >---------------------------------------------------------------------------

@pytest.fixture
def ft_radar():
    # (latitude, longitude, altitude, raio do mapa em km)
    return obc.GeometriaRadar(-30.0, -52.0, 200.0, 240.0)

# < gera_nowcast >-----------------------------------------------------------------------

def test_gera_nowcast_todos_valores_nao_finitos_levanta_valueerror(ft_radar):
    lnp_refl = np.full((4, 20, 20), np.nan)

    with pytest.raises(ValueError, match="não finitos"):
        nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2)

# -------------------------------------------------------------------------------------
def test_gera_nowcast_um_unico_frame_triplica_e_gera_previsao(ft_radar, tmp_path):
    lnp_refl = np.random.default_rng(5).uniform(20, 45, size=(20, 20))

    lz_f, lr_f, ldct_meta = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=3)

    assert (3, 20, 20) == lz_f.shape
    assert (3, 20, 20) == lr_f.shape
    assert isinstance(ldct_meta, dict)

# -------------------------------------------------------------------------------------
def test_gera_nowcast_sequencia_gera_previsao(ft_radar, tmp_path):
    lrng = np.random.default_rng(6)
    lnp_base = lrng.uniform(20, 45, size=(24, 24))
    lnp_shifted = np.roll(lnp_base, shift=1, axis=1)
    lnp_refl = np.stack([lnp_base, lnp_base, lnp_base, lnp_shifted])


    lz_f, lr_f, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2)

    assert (2, 24, 24) == lz_f.shape

# -------------------------------------------------------------------------------------
def test_gera_nowcast_eco_abaixo_do_limiar_e_sem_chuva(ft_radar, tmp_path):
    # eco de 30 dBZ: abaixo do limiar padrão (36) não há o que prever
    lnp_refl = np.full((4, 20, 20), -32.0)
    lnp_refl[:, 5:10, 5:10] = 30.0

    lz_f, lr_f, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2)

    assert lz_f is None
    assert lr_f is None

    # limiar desligado (-32): o mesmo eco é previsto
    lz_f, _, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2, ff_limiar_dbz=-32.0)

    assert (2, 20, 20) == lz_f.shape

# -------------------------------------------------------------------------------------
def test_transforma_chuva_em_db():
    lnp_mm_h = np.array([[[10.0, 0.0], [0.05, 1.0]]])

    lnp_db = nc.transforma_chuva_em_db(lnp_mm_h, {"transform": None})

    # 10*log10(R); abaixo de 0,1 mm/h vale CF_VALOR_ZERO_DB
    assert np.allclose([[[10.0, nc.CF_VALOR_ZERO_DB], [nc.CF_VALOR_ZERO_DB, 0.0]]], lnp_db)
    # o original não é alterado
    assert 10.0 == lnp_mm_h[0, 0, 0]

# -------------------------------------------------------------------------------------
def test_gera_nowcast_divide_o_movimento_pelo_intervalo_medio(ft_radar, monkeypatch):
    # LK falso: 3 px/intervalo; intervalos de 1, 1,5 e 1,5 passo (média 4/3)
    ldct_visto = {}

    def _metodo(fs_nome):
        if "lucaskanade" == fs_nome:
            return lambda fnp: np.full((2,) + fnp.shape[1:], 3.0)
        return None

    def _extrapola(fnp_campo, fnp_v, fi_passos):
        ldct_visto["v"] = fnp_v
        return np.stack([fnp_campo] * fi_passos)

    monkeypatch.setattr(nc.ps.motion, "get_method", _metodo)
    monkeypatch.setattr(nc.ps.nowcasts, "get_method", lambda fs_nome: _extrapola)

    lnp_refl = np.full((4, 10, 10), 45.0)
    nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2, ft_intervalos_relativos=(1.0, 1.5, 1.5))

    assert np.allclose(ldct_visto["v"], 3.0 / (4.0 / 3.0))

# < limiar de movimento >---------------------------------------------------------------

def _eco_fraco_com_nucleo() -> np.ndarray:
    lnp = np.full((4, 32, 32), -32.0, dtype=np.float32)
    lnp[:, 4:28, 4:28] = 25.0
    lnp[:, 14:18, 14:18] = 45.0
    return lnp

# -------------------------------------------------------------------------------------
def test_lucas_kanade_ve_o_campo_amplo_e_so_a_chuva_e_extrapolada(ft_radar, monkeypatch):
    ldct_visto = {}

    def _metodo(fs_nome):
        def _lk(fnp_db):
            ldct_visto["lk"] = fnp_db
            return np.zeros((2,) + fnp_db.shape[1:])
        return _lk

    def _extrapola(fnp_campo, fnp_v, fi_passos):
        ldct_visto["campo"] = fnp_campo
        return np.stack([fnp_campo] * fi_passos)

    monkeypatch.setattr(nc.ps.motion, "get_method", _metodo)
    monkeypatch.setattr(nc.ps.nowcasts, "get_method", lambda fs_nome: _extrapola)

    nc.gera_nowcast(_eco_fraco_com_nucleo(), ft_radar, fi_num_passos=2,
                    ff_limiar_dbz=36.0, ff_limiar_movimento_dbz=20.0)

    # o LK viu chuva no eco fraco; o campo extrapolado só tem o núcleo
    assert ldct_visto["lk"][-1, 5, 5] > nc.CF_VALOR_ZERO_DB
    assert 0.0 == ldct_visto["campo"][5, 5]
    assert ldct_visto["campo"][15, 15] > 0.0

# < the end >----------------------------------------------------------------------------
