# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_catalog
testes unitários de ofl_catalog (caminho do CAPPI com preset e fallback
plano, filtros preset/quality, conversão do "fora da cobertura" em NaN e
meio-lado da grade)

2026.nov  mlabru  modo operacional: busca_entradas_operacionais e
                  verifica_espacamento

2026.out  mlabru  nomes novos das funções testadas (refatoração de legibilidade)

2026.out  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import pathlib
import sqlite3

# numPy
import numpy as np

# model
import work.ofl_catalog as oc

# < monta_caminho_cappi >----------------------------------------------------------------

def test_monta_caminho_cappi_com_preset():
    lpth = oc.monta_caminho_cappi("/cappi", "STI", 250, 123, "nwc250v2")
    assert pathlib.Path("/cappi/nwc250v2/STI_250/STI_250_123.npy") == lpth

# -------------------------------------------------------------------------------------
def test_monta_caminho_cappi_sem_preset_usa_layout_plano():
    assert pathlib.Path("/cappi/CGU_400_123.npy") == oc.monta_caminho_cappi("/cappi", "CGU", 400, 123)
    assert pathlib.Path("/cappi/CGU_400_123.npy") == oc.monta_caminho_cappi("/cappi", "CGU", 400, 123, None)

# < filtros >----------------------------------------------------------------------------

def _catalog(tmp_path):
    lconn = sqlite3.connect(tmp_path / "catalog.db")
    lconn.row_factory = sqlite3.Row
    lconn.execute("""CREATE TABLE sequences (
                         radar TEXT, alcance INTEGER,
                         input_1 INTEGER, input_2 INTEGER, input_3 INTEGER,
                         input_4 INTEGER, target INTEGER, quality INTEGER,
                         preset TEXT)""")
    # (target, quality, preset)
    for li_target, li_qlt, ls_preset in ((100, 0, "nwc250v2"), (200, 1, "nwc250v2"),
                                         (300, 0, "nwc250v1")):
        lconn.execute("INSERT INTO sequences VALUES ('STI', 250, 1, 2, 3, 4, ?, ?, ?)",
                      (li_target, li_qlt, ls_preset))
    lconn.commit()
    return lconn

# -------------------------------------------------------------------------------------
def test_busca_sequencia_mais_recente_sem_filtro(tmp_path):
    assert 300 == oc.busca_sequencia_mais_recente(_catalog(tmp_path), "STI", 250)["target"]

# -------------------------------------------------------------------------------------
def test_busca_sequencia_mais_recente_filtra_preset_e_quality(tmp_path):
    lconn = _catalog(tmp_path)

    assert 200 == oc.busca_sequencia_mais_recente(lconn, "STI", 250, fs_preset="nwc250v2")["target"]
    assert 100 == oc.busca_sequencia_mais_recente(lconn, "STI", 250, fs_preset="nwc250v2",
                                         fi_quality_maxima=0)["target"]
    assert oc.busca_sequencia_mais_recente(lconn, "STI", 250, fs_preset="xx") is None

# -------------------------------------------------------------------------------------
def test_busca_sequencia_mais_recente_por_target(tmp_path):
    lconn = _catalog(tmp_path)

    assert 200 == oc.busca_sequencia_mais_recente(lconn, "STI", 250, fi_target=200)["target"]
    assert oc.busca_sequencia_mais_recente(lconn, "STI", 250, fi_target=201) is None

# -------------------------------------------------------------------------------------
def test_lista_sequencias_filtra_quality(tmp_path):
    llst = oc.lista_sequencias(_catalog(tmp_path), "STI", 250, fi_quality_maxima=0)
    assert [300, 100] == [ld["target"] for ld in llst]

# < busca_caminho_cappi_registrado >-----------------------------------------------------

def test_busca_caminho_cappi_registrado(tmp_path):
    lconn = _catalog(tmp_path)

    # catálogo sem cappi_products -> None, sem exceção
    assert oc.busca_caminho_cappi_registrado(lconn, "STI", 250, 1) is None

    lconn.execute("""CREATE TABLE cappi_products (radar TEXT, alcance INTEGER,
                         timestamp INTEGER, preset TEXT, cappi_path TEXT)""")
    lconn.execute("INSERT INTO cappi_products VALUES ('STI', 250, 1, 'nwc250v2', '/a/b.npy')")

    assert "/a/b.npy" == oc.busca_caminho_cappi_registrado(lconn, "STI", 250, 1)
    assert "/a/b.npy" == oc.busca_caminho_cappi_registrado(lconn, "STI", 250, 1, "nwc250v2")
    assert oc.busca_caminho_cappi_registrado(lconn, "STI", 250, 1, "nwc400v2") is None
    assert oc.busca_caminho_cappi_registrado(lconn, "STI", 250, 2) is None

# < carrega_cappi / calcula_raio_da_grade_km >-------------------------------------------

def test_carrega_cappi_converte_nodata_em_nan_e_mantem_sem_eco(tmp_path):
    lnp = np.array([[-9999.0, -32.0], [10.0, 45.5]], dtype=np.float32)
    np.save(tmp_path / "c.npy", lnp)

    lnp_lido = oc.carrega_cappi(tmp_path / "c.npy")

    assert np.isnan(lnp_lido[0, 0])
    assert -32.0 == lnp_lido[0, 1]
    assert np.float32 == lnp_lido.dtype
    assert 45.5 == lnp_lido[1, 1]

# -------------------------------------------------------------------------------------
def test_carrega_pilha_cappi_empilha_na_ordem(tmp_path):
    for li in range(3):
        np.save(tmp_path / f"{li}.npy", np.full((2, 2), float(li)))

    lnp = oc.carrega_pilha_cappi([tmp_path / f"{li}.npy" for li in range(3)])

    assert (3, 2, 2) == lnp.shape
    assert [0.0, 1.0, 2.0] == [float(lnp[li, 0, 0]) for li in range(3)]

# -------------------------------------------------------------------------------------
def test_calcula_raio_da_grade_km_das_grades_dos_presets():
    assert 250.0 == oc.calcula_raio_da_grade_km((500, 500))
    assert 300.0 == oc.calcula_raio_da_grade_km((4, 600, 600))

# < modo operacional >-------------------------------------------------------------------

CI_T0 = 1_781_000_000

def _catalogo_de_produtos(tmp_path, flst_produtos: list) -> sqlite3.Connection:
    """
    catálogo só com cappi_products; cada produto é
    (timestamp, preset, origin, status) do par STI 250.
    """
    lpth_db = tmp_path / "catalog.db"
    lconn = sqlite3.connect(lpth_db)
    lconn.execute("""CREATE TABLE cappi_products (radar TEXT, alcance INTEGER,
                     timestamp INTEGER, preset TEXT, origin TEXT, status INTEGER)""")
    for lt_produto in flst_produtos:
        lconn.execute("INSERT INTO cappi_products VALUES ('STI', 250, ?, ?, ?, ?)", lt_produto)
    lconn.commit()
    lconn.close()

    return oc.abre_catalogo_somente_leitura(str(lpth_db))

# -------------------------------------------------------------------------------------
def test_busca_entradas_operacionais_pega_os_4_observados_mais_recentes(tmp_path):
    llst = [(CI_T0 + li * 600, "nwc250v2", "observed", 2) for li in range(6)]
    # interpolado, falho e de outro alcance/preset não entram
    llst.append((CI_T0 + 6 * 600, "nwc250v2", "interpolated", 2))
    llst.append((CI_T0 + 7 * 600, "nwc250v2", "observed", 3))
    lconn = _catalogo_de_produtos(tmp_path, llst)

    ldct = oc.busca_entradas_operacionais(lconn, "STI", 250)

    assert [CI_T0 + li * 600 for li in range(2, 6)] == oc.lista_timestamps_de_entrada(ldct)
    assert "nwc250v2" == ldct["preset"]
    assert ldct["target"] is None
    assert oc.busca_entradas_operacionais(lconn, "STI", 400) is None

# -------------------------------------------------------------------------------------
def test_busca_entradas_operacionais_ate_a_ultima_entrada_pedida(tmp_path):
    llst = [(CI_T0 + li * 600, "nwc250v2", "observed", 2) for li in range(6)]
    lconn = _catalogo_de_produtos(tmp_path, llst)

    ldct = oc.busca_entradas_operacionais(lconn, "STI", 250, fi_ultima_entrada=CI_T0 + 3 * 600)

    assert [CI_T0 + li * 600 for li in range(4)] == oc.lista_timestamps_de_entrada(ldct)

# -------------------------------------------------------------------------------------
def test_busca_entradas_operacionais_serie_curta_e_parcial(tmp_path):
    llst = [(CI_T0 + li * 600, "nwc250v2", "observed", 2) for li in range(2)]
    lconn = _catalogo_de_produtos(tmp_path, llst)

    ldct = oc.busca_entradas_operacionais(lconn, "STI", 250)

    # input_1 é sempre o mais antigo
    assert [CI_T0, CI_T0 + 600] == oc.lista_timestamps_de_entrada(ldct)
    assert "só 2 volume(s)" in oc.verifica_espacamento(oc.lista_timestamps_de_entrada(ldct))

# -------------------------------------------------------------------------------------
def test_verifica_espacamento():
    # oscilação real do radar (~586..622 s) é aceita
    assert oc.verifica_espacamento([0, 586, 1208, 1810]) is None
    # um volume perdido (buraco de 20 min) invalida a série
    assert "1200 s" in oc.verifica_espacamento([0, 600, 1800, 2400])
    # volumes próximos demais também
    assert oc.verifica_espacamento([0, 600, 900, 1500]) is not None

# < the end >----------------------------------------------------------------------------
