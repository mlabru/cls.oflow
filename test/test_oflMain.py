# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_oflMain
testes unitários de oflMain (arg_parse, main() lendo sequência do catálogo
SQLite, e o contrato de contenção de exceções de executa_backend -- nunca
propaga, sempre retorna (nome, sucesso, erro))

2026.nov  mlabru  histórico de previsões (--historico-previsoes): verificação
                  tardia em todos os leads, "por_lead" e FSS no verify.json.

2026.nov  mlabru  --limiar-dbz (padrão OFL_LIMIAR_CHUVA_DBZ/36) chega ao
                  backend e é gravado em referencia.json.

2026.nov  mlabru  o desenho dos frames (ofl_desenho) é chamado pelo oflMain:
                  fixture desenhos (registra as chamadas, sem cartopy).

2026.nov  mlabru  modo operacional (--operacional/--ultima-entrada), código
                  de saída 2 e verificação da previsão anterior.

2026.out  mlabru  backends injetados via MLST_BACKENDS_DISPONIVEIS e
                  gera_nowcast(); tarefas como no.TarefaBackend.

2026.out  mlabru  caminho com preset, passo de tempo e raio derivados da
                  sequência/grade, --verify (verify.json) e gravação da
                  previsão (<prefix>.npy) por _run_backend.

2026.ago  mlabru  atualizado para o novo contrato de CLI (--radar/--alcance/
                  --catalog/--cappi-dir em vez de 3 arquivos .mvol
                  posicionais) e para o caminho de leitura de sequência via
                  apps/ofl_catalog.py.

2026.ago  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import os
import pathlib
import sqlite3
import subprocess
import sys

# numPy
import numpy as np

# pytest
import pytest

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_backend_comum as obc

# model
import oflMain as no

# < helpers >----------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def desenhos(monkeypatch):
    """
    troca o desenho dos frames por um registro das chamadas: os testes do
    oflMain não precisam do mapa (cartopy), e o desenho em si é testado em
    test_ofl_desenho. Cada item: (nome_backend, passo_minutos, prefixo, shape).
    """
    llst_chamadas = []

    def _registra(fnp_previsao_dbz, ft_radar, fs_nome_backend, fi_passo_minutos,
                  fs_prefixo_saida):
        llst_chamadas.append((fs_nome_backend, fi_passo_minutos, fs_prefixo_saida,
                              fnp_previsao_dbz.shape))

    monkeypatch.setattr(no.ode, "salva_frames_da_previsao", _registra)

    return llst_chamadas

# -------------------------------------------------------------------------------------

def _injeta_backend(monkeypatch, fs_nome: str, fmod) -> None:
    """
    substitui o backend work.ofl_<fs_nome> por fmod. "import work.ofl_x as m"
    resolve pelo atributo do pacote work (já preenchido pelo import real no
    topo do oflMain), então trocar só sys.modules não basta.
    """
    import work

    monkeypatch.setitem(sys.modules, f"work.ofl_{fs_nome}", fmod)
    monkeypatch.setattr(work, f"ofl_{fs_nome}", fmod, raising=False)

# < arg_parse >--------------------------------------------------------------------------

def test_arg_parse_defaults(monkeypatch):
    monkeypatch.delenv("OFL_CATALOG_DB", raising=False)
    monkeypatch.delenv("OFL_CAPPI_DIR", raising=False)
    monkeypatch.delenv("OFL_LIMIAR_CHUVA_DBZ", raising=False)
    monkeypatch.setattr(sys, "argv", ["oflMain.py", "-r", "CGU", "-a", "400"])

    largs = no.arg_parse()

    assert "CGU" == largs.radar
    assert 400 == largs.alcance
    assert "nowcast" == largs.prefix
    # opções sem uso removidas
    assert not hasattr(largs, "mask")
    assert not hasattr(largs, "shape")
    assert "./data/dbase/catalog.db" == largs.catalog
    assert "./data/cappi" == largs.cappi_dir
    assert "./data/cache/nowcast" == largs.saida
    # limiar de chuva padrão: 36 dBZ
    assert 36.0 == largs.limiar_dbz

# -------------------------------------------------------------------------------------
def test_arg_parse_exige_radar_e_alcance(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["oflMain.py"])

    try:
        no.arg_parse()
        assert False, "deveria ter chamado sys.exit por --radar/--alcance ausentes"
    except SystemExit as le_err:
        assert 0 != le_err.code

# -------------------------------------------------------------------------------------
def test_arg_parse_env_vars_definem_defaults(monkeypatch):
    monkeypatch.setenv("OFL_CATALOG_DB", "/env/catalog.db")
    monkeypatch.setenv("OFL_CAPPI_DIR", "/env/cappi")
    monkeypatch.setattr(sys, "argv", ["oflMain.py", "-r", "CGU", "-a", "400"])

    largs = no.arg_parse()

    assert "/env/catalog.db" == largs.catalog
    assert "/env/cappi" == largs.cappi_dir

# -------------------------------------------------------------------------------------
def test_arg_parse_limiar_por_env_e_por_opcao(monkeypatch, capsys):
    monkeypatch.setenv("OFL_LIMIAR_CHUVA_DBZ", "30")
    monkeypatch.setattr(sys, "argv", ["oflMain.py", "-r", "CGU", "-a", "400"])
    assert 30.0 == no.arg_parse().limiar_dbz

    # a opção vence a variável de ambiente
    monkeypatch.setattr(sys, "argv", ["oflMain.py", "-r", "CGU", "-a", "400",
                                      "--limiar-dbz", "-32"])
    assert -32.0 == no.arg_parse().limiar_dbz

    # valor inválido: mensagem de uso (código 2), não traceback
    monkeypatch.setenv("OFL_LIMIAR_CHUVA_DBZ", "abc")
    monkeypatch.setattr(sys, "argv", ["oflMain.py", "-r", "CGU", "-a", "400"])
    try:
        no.arg_parse()
        assert False, "deveria ter recusado"
    except SystemExit as le_saida:
        assert 2 == le_saida.code

# < nwc_catalog (via oc.*) >-------------------------------------------------------------

def test_monta_caminho_cappi_segue_convencao():
    lpth = no.oc.monta_caminho_cappi("/cappi", "CGU", 400, 123)
    assert pathlib.Path("/cappi/CGU_400_123.npy") == lpth

# < main() -- leitura de sequência do catálogo >-----------------------------------------

def _make_catalog(tmp_path, fi_alcance=400, fi_timestamps=(10, 20, 30, 40),
                  fv_com_geometria=True):
    """
    monta um catalog.db temporário com o schema mínimo (sequences,
    radar_sites) e retorna seu caminho.
    """
    lpth_db = tmp_path / "catalog.db"
    lconn = sqlite3.connect(lpth_db)

    lconn.execute("""CREATE TABLE sequences (
                         radar TEXT, alcance INTEGER,
                         input_1 INTEGER, input_2 INTEGER,
                         input_3 INTEGER, input_4 INTEGER,
                         target INTEGER)""")
    lconn.execute("""CREATE TABLE radar_sites (
                         radar TEXT PRIMARY KEY,
                         latitude REAL, longitude REAL, altitude REAL)""")

    lconn.execute("INSERT INTO sequences VALUES (?, ?, ?, ?, ?, ?, ?)",
                  ("CGU", fi_alcance, *fi_timestamps, fi_timestamps[-1] + 10))

    if fv_com_geometria:
        lconn.execute("INSERT INTO radar_sites VALUES (?, ?, ?, ?)",
                      ("CGU", -23.5, -46.6, 760.0))

    lconn.commit()
    lconn.close()

    return lpth_db

# -------------------------------------------------------------------------------------
def _make_cappi_files(tmp_path, radar, alcance, timestamps, shape=(4, 4)):
    """
    grava um .npy por timestamp seguindo a convenção de nome esperada.
    """
    lpth_cappi_dir = tmp_path / "cappi"
    lpth_cappi_dir.mkdir()

    for li_ts in timestamps:
        lnp = np.full(shape, float(li_ts), dtype=np.float32)
        np.save(lpth_cappi_dir / f"{radar}_{alcance}_{li_ts}.npy", lnp)

    return lpth_cappi_dir

# -------------------------------------------------------------------------------------
def test_main_monta_stack_e_lt_radar_a_partir_do_catalogo(tmp_path, monkeypatch):
    ltimestamps = (10, 20, 30, 40)
    lpth_db = _make_catalog(tmp_path, fi_alcance=400, fi_timestamps=ltimestamps)
    lpth_cappi_dir = _make_cappi_files(tmp_path, "CGU", 400, ltimestamps)

    monkeypatch.setattr(sys, "argv",
                        ["oflMain.py", "-r", "CGU", "-a", "400",
                         "--catalog", str(lpth_db), "--cappi-dir", str(lpth_cappi_dir),
                         "-s", str(tmp_path / "saida")])

    # sem nenhum backend disponível -> main() retorna 1 após montar o stack,
    # mas antes disso já exercitou toda a leitura do catálogo
    monkeypatch.setattr(no, "MLST_BACKENDS_DISPONIVEIS", [])

    lret = no.main()

    assert 1 == lret

# -------------------------------------------------------------------------------------
def test_main_sem_sequencia_retorna_1(tmp_path, monkeypatch):
    lpth_db = tmp_path / "catalog.db"
    lconn = sqlite3.connect(lpth_db)
    lconn.execute("""CREATE TABLE sequences (
                         radar TEXT, alcance INTEGER,
                         input_1 INTEGER, input_2 INTEGER,
                         input_3 INTEGER, input_4 INTEGER,
                         target INTEGER)""")
    lconn.execute("""CREATE TABLE radar_sites (
                         radar TEXT PRIMARY KEY,
                         latitude REAL, longitude REAL, altitude REAL)""")
    lconn.commit()
    lconn.close()

    monkeypatch.setattr(sys, "argv",
                        ["oflMain.py", "-r", "CGU", "-a", "400", "--catalog", str(lpth_db)])

    assert 1 == no.main()

# -------------------------------------------------------------------------------------
def test_main_sem_geometria_retorna_1(tmp_path, monkeypatch):
    ltimestamps = (10, 20, 30, 40)
    lpth_db = _make_catalog(tmp_path, fi_alcance=400, fi_timestamps=ltimestamps,
                            fv_com_geometria=False)
    lpth_cappi_dir = _make_cappi_files(tmp_path, "CGU", 400, ltimestamps)

    monkeypatch.setattr(sys, "argv",
                        ["oflMain.py", "-r", "CGU", "-a", "400",
                         "--catalog", str(lpth_db), "--cappi-dir", str(lpth_cappi_dir)])

    assert 1 == no.main()

# -------------------------------------------------------------------------------------
def test_main_cappi_ausente_retorna_1(tmp_path, monkeypatch):
    ltimestamps = (10, 20, 30, 40)
    lpth_db = _make_catalog(tmp_path, fi_alcance=400, fi_timestamps=ltimestamps)
    # não grava nenhum .npy -- diretório vazio
    lpth_cappi_dir = tmp_path / "cappi"
    lpth_cappi_dir.mkdir()

    monkeypatch.setattr(sys, "argv",
                        ["oflMain.py", "-r", "CGU", "-a", "400",
                         "--catalog", str(lpth_db), "--cappi-dir", str(lpth_cappi_dir)])

    assert 1 == no.main()

# -------------------------------------------------------------------------------------
def test_main_cappi_ausente_loga_caminho_procurado_e_o_do_catalogo(tmp_path, monkeypatch,
                                                                    caplog):
    ltimestamps = (10, 20, 30, 40)
    lpth_db = _make_catalog(tmp_path, fi_alcance=400, fi_timestamps=ltimestamps)
    # o 27.nowcast gravou os .npy em outra raiz (ex: OFL_CAPPI_DIR errado)
    (tmp_path / "outra").mkdir()
    lpth_outra = _make_cappi_files(tmp_path / "outra", "CGU", 400, ltimestamps)
    lconn = sqlite3.connect(lpth_db)
    lconn.execute("""CREATE TABLE cappi_products (radar TEXT, alcance INTEGER,
                         timestamp INTEGER, preset TEXT, cappi_path TEXT)""")
    lconn.executemany("INSERT INTO cappi_products VALUES ('CGU', 400, ?, 'p', ?)",
                      [(li, str(lpth_outra / f"CGU_400_{li}.npy")) for li in ltimestamps])
    lconn.commit()
    lconn.close()

    lpth_cappi_dir = tmp_path / "cappi"
    lpth_cappi_dir.mkdir()

    monkeypatch.setattr(sys, "argv",
                        ["oflMain.py", "-r", "CGU", "-a", "400",
                         "--catalog", str(lpth_db), "--cappi-dir", str(lpth_cappi_dir)])

    assert 1 == no.main()
    assert f"{lpth_cappi_dir / 'CGU_400_10.npy'} (--cappi-dir={lpth_cappi_dir})" in caplog.text
    assert f"o catálogo registra este CAPPI em {lpth_outra / 'CGU_400_10.npy'} (existe" \
        in caplog.text

# -------------------------------------------------------------------------------------
def test_import_forca_matplotlib_agg_mesmo_com_display():
    # com DISPLAY o matplotlib escolheria QtAgg, e o Qt aborta nos processos
    # do Pool (worker morto -> Pool trava até o timeout do shell)
    ldct_env = {lk: lv for lk, lv in os.environ.items() if "MPLBACKEND" != lk}
    # apps/ e o pacote comum (CLS_PYLIB, como o cls_setup_pythonpath faz em produção)
    ldct_env.update({"DISPLAY": ":0",
                     "PYTHONPATH": f"{pathlib.Path(no.__file__).parent}:{os.environ['CLS_PYLIB']}"})

    lproc = subprocess.run([sys.executable, "-c",
                            "import oflMain, matplotlib; print(matplotlib.get_backend())"],
                           env=ldct_env, capture_output=True, text=True)

    # última linha -- o pysteps imprime a própria configuração ao ser importado
    assert "agg" == lproc.stdout.split()[-1].lower()

# < main() -- dados no layout do 27.nowcast (preset, 10 min, ±300 km) >------------------

class _PoolSerial:
    """
    substituto de multiprocessing.Pool que roda as tarefas no próprio
    processo (os backends falsos ficam visíveis via sys.modules).
    """
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, ff, flst):
        return [ff(lt) for lt in flst]

# -------------------------------------------------------------------------------------
def _make_catalog_nwc(tmp_path, fi_alcance=400, fs_preset="nwc400v2", fi_quality=0,
                      fi_t0=1_781_000_000, fi_dt=600):
    """
    catálogo com o schema atual do 27.nowcast (sequences.preset/quality).
    """
    lpth_db = tmp_path / "catalog.db"
    lconn = sqlite3.connect(lpth_db)

    lconn.execute("""CREATE TABLE sequences (
                         id INTEGER PRIMARY KEY AUTOINCREMENT,
                         radar TEXT, alcance INTEGER,
                         input_1 INTEGER, input_2 INTEGER,
                         input_3 INTEGER, input_4 INTEGER,
                         target INTEGER, quality INTEGER, created_at TEXT,
                         preset TEXT)""")
    lconn.execute("""CREATE TABLE radar_sites (
                         radar TEXT PRIMARY KEY,
                         latitude REAL, longitude REAL, altitude REAL)""")

    ltimestamps = tuple(fi_t0 + li * fi_dt for li in range(5))
    lconn.execute("""INSERT INTO sequences (radar, alcance, input_1, input_2, input_3,
                                            input_4, target, quality, preset)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                  ("STI", fi_alcance, *ltimestamps, fi_quality, fs_preset))
    lconn.execute("INSERT INTO radar_sites VALUES (?, ?, ?, ?)",
                  ("STI", -29.225, -54.930, 430.0))
    lconn.commit()
    lconn.close()

    return lpth_db, ltimestamps

# -------------------------------------------------------------------------------------
def _make_cappi_nwc(tmp_path, fs_preset, fs_radar, fi_alcance, ftimestamps, fi_n=6):
    """
    grava os CAPPIs no layout <cappi>/<preset>/<R>_<A>/<R>_<A>_<ts>.npy, com
    borda fora da cobertura (-9999), fundo sem eco (-32) e um eco de 40 dBZ.
    """
    lpth_cappi = tmp_path / "cappi"
    lpth_dir = lpth_cappi / fs_preset / f"{fs_radar}_{fi_alcance}"
    lpth_dir.mkdir(parents=True)

    for li_ts in ftimestamps:
        lnp = np.full((fi_n, fi_n), -32.0, dtype=np.float32)
        lnp[0, :] = -9999.0
        lnp[2:4, 2:4] = 40.0
        np.save(lpth_dir / f"{fs_radar}_{fi_alcance}_{li_ts}.npy", lnp)

    return lpth_cappi

# -------------------------------------------------------------------------------------
def test_main_layout_nwc_passo_raio_e_verify(tmp_path, monkeypatch, desenhos):
    lpth_db, ltimestamps = _make_catalog_nwc(tmp_path)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, ltimestamps)
    lpth_saida = tmp_path / "saida"

    llst_chamadas = []

    def _apply(f_refl, ft_radar, **k):
        llst_chamadas.append((f_refl, ft_radar, k))
        # previsão = persistência do último frame (NaN -> sem eco)
        lnp_last = np.nan_to_num(f_refl[-1], nan=-32.0)
        return obc.ResultadoNowcast(np.stack([lnp_last] * k["fi_num_passos"]), None, {})

    lmod_fake = type(sys)("ofl_opencv_fake_nwc")
    lmod_fake.gera_nowcast = _apply
    _injeta_backend(monkeypatch, "opencv", lmod_fake)

    monkeypatch.setattr(no, "MLST_BACKENDS_DISPONIVEIS", ["opencv"])
    monkeypatch.setattr(no.mp, "Pool", _PoolSerial)

    monkeypatch.setattr(sys, "argv",
                        ["oflMain.py", "-r", "STI", "-a", "400",
                         "--catalog", str(lpth_db), "--cappi-dir", str(lpth_cappi),
                         "-s", str(lpth_saida), "--preset", "nwc400v2",
                         "--quality-max", "0", "--verify"])

    assert 0 == no.main()

    lnp_refl, lt_radar, ldct_k = llst_chamadas[0]

    # -9999 (fora da cobertura) virou NaN antes de chegar ao backend
    assert np.isnan(lnp_refl[:, 0, :]).all()
    assert (-32.0 == lnp_refl[:, 1, 0]).all()
    # o backend só calcula: não recebe passo nem prefixo
    assert {"fi_num_passos", "ff_limiar_dbz", "ft_intervalos_relativos",
            "ff_limiar_movimento_dbz"} == set(ldct_k)
    # limiar de movimento padrão (20 dBZ), abaixo do de chuva (36)
    assert 20.0 == ldct_k["ff_limiar_movimento_dbz"]
    # série regular (600 s): todos os intervalos valem 1 passo nominal
    assert (1.0, 1.0, 1.0) == ldct_k["ft_intervalos_relativos"]
    # passo de tempo vem da sequência (600 s -> 10 min), não mais 5 fixo, e
    # vai para o desenho dos frames
    # (o painel de persistência é desenhado com o mesmo passo)
    assert [("opencv", 10), ("persistencia", 10)] == sorted(lt[:2] for lt in desenhos)
    # raio do mapa vem da grade (6x6 a 1 km/px -> 3 km), não do alcance (400)
    assert 3.0 == lt_radar.raio_mapa_km

    ldct_v = __import__("json").loads((lpth_saida / "verify.json").read_text())
    assert 1 == ldct_v["lead"]
    assert "nwc400v2" == ldct_v["preset"]
    assert 1.0 == ldct_v["backends"]["opencv"]["limiares"]["36"]["csi"]
    # limiar de chuva 36: 20 e 30 dBZ não são verificáveis
    assert ["36", "40"] == list(ldct_v["backends"]["opencv"]["limiares"])
    assert ["36", "40"] == list(ldct_v["persistencia"]["limiares"])
    # o painel de persistência não é verificado como backend
    assert ["opencv"] == list(ldct_v["backends"])

    # referencia.json, para o GIF montado do oflMakGIF
    ldct_r = __import__("json").loads((lpth_saida / "referencia.json").read_text())
    assert ltimestamps[3] == ldct_r["referencia"]
    assert ltimestamps[4] == ldct_r["target"]
    assert 10 == ldct_r["timestep_min"]
    assert ["opencv"] == ldct_r["backends"]
    assert ["persistencia", "opencv"] == ldct_r["paineis"]
    assert ("STI", 400) == (ldct_r["radar"], ldct_r["alcance"])

# -------------------------------------------------------------------------------------
def test_main_prefix_nomeia_frames_e_previsao(tmp_path, monkeypatch, desenhos):
    lpth_db, ltimestamps = _make_catalog_nwc(tmp_path)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, ltimestamps)
    lpth_saida = tmp_path / "saida"

    def _apply(f_refl, ft_radar, **k):
        lnp_last = np.nan_to_num(f_refl[-1], nan=-32.0)
        return obc.ResultadoNowcast(np.stack([lnp_last] * k["fi_num_passos"]), None, {})

    lmod_fake = type(sys)("ofl_opencv_fake_prefix")
    lmod_fake.gera_nowcast = _apply
    _injeta_backend(monkeypatch, "opencv", lmod_fake)
    monkeypatch.setattr(no, "MLST_BACKENDS_DISPONIVEIS", ["opencv"])
    monkeypatch.setattr(no.mp, "Pool", _PoolSerial)

    monkeypatch.setattr(sys, "argv",
                        ["oflMain.py", "-r", "STI", "-a", "400", "-p", "STI_400",
                         "--catalog", str(lpth_db), "--cappi-dir", str(lpth_cappi),
                         "-s", str(lpth_saida), "--verify"])

    assert 0 == no.main()

    # frames em <saida>/<backend>/<prefix>_NN.png; a verificação lê <prefix>.npy
    assert {str(lpth_saida / "opencv" / "STI_400"),
            str(lpth_saida / "persistencia" / "STI_400")} == {lt[2] for lt in desenhos}
    # a persistência é só desenhada: sem .npy
    assert not (lpth_saida / "persistencia" / "STI_400.npy").exists()
    assert (lpth_saida / "opencv" / "STI_400.npy").exists()
    assert (lpth_saida / "verify.json").exists()

# -------------------------------------------------------------------------------------
def test_main_filtro_de_quality_sem_correspondencia_retorna_1(tmp_path, monkeypatch):
    lpth_db, ltimestamps = _make_catalog_nwc(tmp_path, fi_quality=1)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, ltimestamps)

    monkeypatch.setattr(sys, "argv",
                        ["oflMain.py", "-r", "STI", "-a", "400",
                         "--catalog", str(lpth_db), "--cappi-dir", str(lpth_cappi),
                         "--quality-max", "0"])

    assert 1 == no.main()

# < executa_backend >--------------------------------------------------------------------

def test_executa_backend_sucesso_retorna_tupla_ok(monkeypatch, tmp_path):
    llst_chamadas = []

    lmod_fake = type(sys)("ofl_opencv_fake")

    def _apply(*a, **k):
        llst_chamadas.append((a, k))
        return obc.ResultadoNowcast(np.ones((6, 4, 4)), None, {})

    lmod_fake.gera_nowcast = _apply

    _injeta_backend(monkeypatch, "opencv", lmod_fake)

    lnp_refl = np.zeros((4, 4, 4))
    ls_prefix = str(tmp_path / "out" / "nowcast")

    lresult = no.executa_backend(no.TarefaBackend("opencv", lnp_refl,
                                                  obc.GeometriaRadar(-30., -52., 200., 240.),
                                                  6, 5, ls_prefix, 36.0))

    assert ("opencv", True, None) == lresult
    assert 1 == len(llst_chamadas)
    # diretório de saída deve ter sido criado antes de chamar o backend
    assert (tmp_path / "out").is_dir()
    # previsão (dBZ) gravada para a verificação no processo pai
    assert (6, 4, 4) == np.load(ls_prefix + ".npy").shape

# -------------------------------------------------------------------------------------
def test_executa_backend_sem_previsao_nao_grava_npy(monkeypatch, tmp_path):
    lmod_fake = type(sys)("ofl_opencv_fake_sem_chuva")
    lmod_fake.gera_nowcast = lambda *a, **k: obc.ResultadoNowcast(None, None, {})
    _injeta_backend(monkeypatch, "opencv", lmod_fake)

    ls_prefix = str(tmp_path / "out" / "nowcast")

    lresult = no.executa_backend(no.TarefaBackend("opencv", np.zeros((4, 4, 4)),
                                                  obc.GeometriaRadar(0., 0., 0., 1.), 6, 10,
                                                  ls_prefix, 36.0))

    assert ("opencv", True, None) == lresult
    assert not pathlib.Path(ls_prefix + ".npy").exists()

# -------------------------------------------------------------------------------------
def test_executa_backend_persistencia_desenha_sem_npy(tmp_path, desenhos):
    lnp_refl = np.full((4, 6, 6), -32.0, dtype=np.float32)
    lnp_refl[-1, 2:4, 2:4] = 45.0
    ls_prefixo = str(tmp_path / "persistencia" / "x")

    lresult = no.executa_backend(no.TarefaBackend(no.CS_PAINEL_PERSISTENCIA, lnp_refl,
                                                  obc.GeometriaRadar(0., 0., 0., 3.),
                                                  6, 10, ls_prefixo, 36.0))

    assert lresult.sucesso, lresult.mensagem_erro
    assert [("persistencia", 10, ls_prefixo, (6, 6, 6))] == desenhos
    assert not pathlib.Path(f"{ls_prefixo}.npy").exists()

# -------------------------------------------------------------------------------------
def test_separa_resultados_dos_paineis(caplog):
    llst = [no.ResultadoBackend("persistencia", False, "boom"),
            no.ResultadoBackend("opencv", False, "x"),
            no.ResultadoBackend("pysteps", True, None)]

    llst_backends = no.separa_resultados_dos_paineis(llst)

    # o painel não conta como backend (nem ok, nem falha); a falha é só avisada
    assert ["opencv", "pysteps"] == [lt.nome_backend for lt in llst_backends]
    assert "painel persistencia falhou: boom" in caplog.text

# -------------------------------------------------------------------------------------
def test_executa_backend_backend_desconhecido_retorna_tupla_falha():
    lresult = no.executa_backend(no.TarefaBackend("xyz", np.zeros((4, 2, 2)),
                                                  obc.GeometriaRadar(0., 0., 0., 1.), 6, 5,
                                                  "prefix", 36.0))

    ls_nome, lv_ok, ls_erro = lresult
    assert "xyz" == ls_nome
    assert lv_ok is False
    assert "backend desconhecido" in ls_erro

# -------------------------------------------------------------------------------------
def test_executa_backend_excecao_do_backend_e_contida(monkeypatch, tmp_path):
    lmod_fake = type(sys)("ofl_opencv_fake_falha")

    def _falha(*a, **k):
        raise RuntimeError("falha simulada no backend")

    lmod_fake.gera_nowcast = _falha
    _injeta_backend(monkeypatch, "opencv", lmod_fake)

    ls_nome, lv_ok, ls_erro = no.executa_backend(
        no.TarefaBackend("opencv", np.zeros((4, 2, 2)), obc.GeometriaRadar(0., 0., 0., 1.),
                         6, 5, str(tmp_path / "prefix"), 36.0))

    assert "opencv" == ls_nome
    assert lv_ok is False
    assert "falha simulada no backend" == ls_erro

# < modo operacional >-------------------------------------------------------------------

CI_T0_OPER = 1_781_000_000

def _make_catalog_operacional(tmp_path, flst_timestamps: list,
                              fs_preset: str="nwc400v2") -> pathlib.Path:
    """
    catálogo com cappi_products (só observados prontos) + radar_sites, sem
    nenhuma linha em sequences: o modo operacional não depende dela.
    """
    lpth_db = tmp_path / "catalog.db"
    lconn = sqlite3.connect(lpth_db)
    lconn.execute("""CREATE TABLE cappi_products (radar TEXT, alcance INTEGER,
                     timestamp INTEGER, preset TEXT, origin TEXT, status INTEGER,
                     cappi_path TEXT)""")
    lconn.execute("""CREATE TABLE radar_sites (radar TEXT PRIMARY KEY,
                     latitude REAL, longitude REAL, altitude REAL)""")
    for li_ts in flst_timestamps:
        lconn.execute("INSERT INTO cappi_products VALUES ('STI', 400, ?, ?, 'observed', 2, NULL)",
                      (li_ts, fs_preset))
    lconn.execute("INSERT INTO radar_sites VALUES ('STI', -29.225, -54.930, 430.0)")
    lconn.commit()
    lconn.close()

    return lpth_db

# -------------------------------------------------------------------------------------
def _injeta_persistencia(monkeypatch, flst_chamadas: list) -> None:
    """
    backend "opencv" falso: previsão = persistência do último frame.
    """
    def _apply(f_refl, ft_radar, **k):
        flst_chamadas.append(f_refl)
        lnp_last = np.nan_to_num(f_refl[-1], nan=-32.0)
        return obc.ResultadoNowcast(np.stack([lnp_last] * k["fi_num_passos"]), None, {})

    lmod_fake = type(sys)("ofl_opencv_fake_oper")
    lmod_fake.gera_nowcast = _apply
    _injeta_backend(monkeypatch, "opencv", lmod_fake)
    monkeypatch.setattr(no, "MLST_BACKENDS_DISPONIVEIS", ["opencv"])
    monkeypatch.setattr(no.mp, "Pool", _PoolSerial)

# -------------------------------------------------------------------------------------
def _argv_operacional(lpth_db, lpth_cappi, lpth_saida, *flst_extra) -> list:
    return ["oflMain.py", "-r", "STI", "-a", "400", "-p", "STI_400",
            "--catalog", str(lpth_db), "--cappi-dir", str(lpth_cappi),
            "-s", str(lpth_saida), *flst_extra]

# -------------------------------------------------------------------------------------
def test_main_operacional_parte_do_ultimo_volume_observado(tmp_path, monkeypatch):
    llst_ts = [CI_T0_OPER + li * 600 for li in range(5)]
    lpth_db = _make_catalog_operacional(tmp_path, llst_ts)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, llst_ts)
    lpth_saida = tmp_path / "saida"

    llst_chamadas = []
    _injeta_persistencia(monkeypatch, llst_chamadas)
    monkeypatch.setattr(sys, "argv",
                        _argv_operacional(lpth_db, lpth_cappi, lpth_saida, "--operacional"))

    assert no.CI_SAIDA_OK == no.main()

    # 4 entradas: os volumes 1..4 (o mais novo é o último observado)
    assert 4 == llst_chamadas[0].shape[0]
    ldct_r = __import__("json").loads((lpth_saida / "referencia.json").read_text())
    assert llst_ts[4] == ldct_r["referencia"]
    assert ldct_r["target"] is None
    assert "operacional" == ldct_r["modo"]
    assert "nwc400v2" == ldct_r["preset"]
    assert 36.0 == ldct_r["limiar_dbz"]

# -------------------------------------------------------------------------------------
def test_main_operacional_serie_com_buraco_retorna_2(tmp_path, monkeypatch):
    # volume perdido entre o 2o e o 3o
    llst_ts = [CI_T0_OPER, CI_T0_OPER + 600, CI_T0_OPER + 1800, CI_T0_OPER + 2400]
    lpth_db = _make_catalog_operacional(tmp_path, llst_ts)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, llst_ts)

    llst_chamadas = []
    _injeta_persistencia(monkeypatch, llst_chamadas)
    monkeypatch.setattr(sys, "argv",
                        _argv_operacional(lpth_db, lpth_cappi, tmp_path / "saida",
                                          "--ultima-entrada", str(llst_ts[-1])))

    assert no.CI_SAIDA_SEM_SERIE_VALIDA == no.main()
    assert [] == llst_chamadas

# -------------------------------------------------------------------------------------
def test_main_operacional_ultima_entrada_nao_observada_retorna_2(tmp_path, monkeypatch):
    llst_ts = [CI_T0_OPER + li * 600 for li in range(4)]
    lpth_db = _make_catalog_operacional(tmp_path, llst_ts)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, llst_ts)

    _injeta_persistencia(monkeypatch, [])
    monkeypatch.setattr(sys, "argv",
                        _argv_operacional(lpth_db, lpth_cappi, tmp_path / "saida",
                                          "--ultima-entrada", str(llst_ts[-1] + 1)))

    assert no.CI_SAIDA_SEM_SERIE_VALIDA == no.main()

# -------------------------------------------------------------------------------------
def test_arg_parse_operacional_recusa_filtros_de_sequencia(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["oflMain.py", "-r", "STI", "-a", "400",
                                      "--ultima-entrada", "10", "--target", "20"])
    try:
        no.arg_parse()
        assert False, "deveria ter recusado"
    except SystemExit as le_saida:
        assert 2 == le_saida.code

    assert "modo operacional" in capsys.readouterr().err

# -------------------------------------------------------------------------------------
def _passada(monkeypatch, lpth_db, lpth_cappi, lpth_saida, fi_ultima, lpth_hist, fb_verify=True):
    """
    uma passada operacional terminando em fi_ultima, com histórico.
    """
    llst_extra = ["--ultima-entrada", str(fi_ultima), "--historico-previsoes", str(lpth_hist)]
    if fb_verify:
        llst_extra.append("--verify")

    monkeypatch.setattr(sys, "argv",
                        _argv_operacional(lpth_db, lpth_cappi, lpth_saida, *llst_extra))
    return no.main()

# -------------------------------------------------------------------------------------
def test_main_operacional_verifica_o_historico_em_todos_os_leads(tmp_path, monkeypatch):
    llst_ts = [CI_T0_OPER + li * 600 for li in range(6)]
    lpth_db = _make_catalog_operacional(tmp_path, llst_ts)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, llst_ts)
    lpth_hist = tmp_path / "hist"
    _injeta_persistencia(monkeypatch, [])

    # 1a passada (série 0..3): nada a verificar, guarda a previsão de t3
    assert no.CI_SAIDA_OK == _passada(monkeypatch, lpth_db, lpth_cappi, tmp_path / "s3",
                                      llst_ts[3], lpth_hist)
    assert not (tmp_path / "s3" / "verify.json").exists()
    assert (lpth_hist / f"{llst_ts[3]}.npz").exists()

    # 2a (série 1..4): verifica t3 no lead +1
    assert no.CI_SAIDA_OK == _passada(monkeypatch, lpth_db, lpth_cappi, tmp_path / "s4",
                                      llst_ts[4], lpth_hist)

    # 3a (série 2..5): verifica t4 no lead +1 e t3 no lead +2
    lpth_saida = tmp_path / "s5"
    assert no.CI_SAIDA_OK == _passada(monkeypatch, lpth_db, lpth_cappi, lpth_saida,
                                      llst_ts[5], lpth_hist)

    ldct_v = __import__("json").loads((lpth_saida / "verify.json").read_text())

    # topo = menor lead, com as chaves lidas pelo tst_report.sh
    assert 1 == ldct_v["lead"]
    assert llst_ts[4] == ldct_v["referencia"]
    assert llst_ts[5] == ldct_v["target"]
    assert "operacional" == ldct_v["modo"]
    assert 1.0 == ldct_v["backends"]["opencv"]["limiares"]["36"]["csi"]
    assert 1.0 == ldct_v["persistencia"]["limiares"]["36"]["csi"]
    # FSS por escala
    assert 1.0 == ldct_v["backends"]["opencv"]["fss"]["36"]["5"]

    # todos os leads
    assert ["1", "2"] == sorted(ldct_v["por_lead"])
    assert 2 == ldct_v["por_lead"]["2"]["lead"]
    assert llst_ts[3] == ldct_v["por_lead"]["2"]["referencia"]

# -------------------------------------------------------------------------------------
def test_main_operacional_historico_sem_verify_so_guarda(tmp_path, monkeypatch):
    llst_ts = [CI_T0_OPER + li * 600 for li in range(5)]
    lpth_db = _make_catalog_operacional(tmp_path, llst_ts)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, llst_ts)
    lpth_hist = tmp_path / "hist"
    _injeta_persistencia(monkeypatch, [])

    for li_ultima, ls_saida in ((llst_ts[3], "s3"), (llst_ts[4], "s4")):
        assert no.CI_SAIDA_OK == _passada(monkeypatch, lpth_db, lpth_cappi, tmp_path / ls_saida,
                                          li_ultima, lpth_hist, fb_verify=False)

    assert not (tmp_path / "s4" / "verify.json").exists()
    assert 2 == len(list(lpth_hist.glob("*.npz")))

# -------------------------------------------------------------------------------------
def test_main_operacional_verify_sem_historico_nao_falha(tmp_path, monkeypatch):
    llst_ts = [CI_T0_OPER + li * 600 for li in range(4)]
    lpth_db = _make_catalog_operacional(tmp_path, llst_ts)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, llst_ts)
    lpth_saida = tmp_path / "saida"
    _injeta_persistencia(monkeypatch, [])

    # sem --historico-previsoes: nada a verificar, nada guardado
    monkeypatch.setattr(sys, "argv",
                        _argv_operacional(lpth_db, lpth_cappi, lpth_saida, "--operacional",
                                          "--verify"))

    assert no.CI_SAIDA_OK == no.main()
    assert not (lpth_saida / "verify.json").exists()

# -------------------------------------------------------------------------------------
def test_arg_parse_historico_so_no_modo_operacional(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["oflMain.py", "-r", "STI", "-a", "400",
                                      "--historico-previsoes", "/tmp/x"])
    try:
        no.arg_parse()
        assert False, "deveria ter recusado"
    except SystemExit as le_saida:
        assert 2 == le_saida.code

    assert "modo operacional" in capsys.readouterr().err

# -------------------------------------------------------------------------------------
def test_main_limiar_dbz_chega_ao_backend(tmp_path, monkeypatch):
    llst_ts = [CI_T0_OPER + li * 600 for li in range(4)]
    lpth_db = _make_catalog_operacional(tmp_path, llst_ts)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, llst_ts)

    llst_limiares = []

    def _apply(f_refl, ft_radar, **k):
        llst_limiares.append((k["ff_limiar_dbz"], k["ff_limiar_movimento_dbz"]))
        return obc.ResultadoNowcast(None, None, {})

    lmod_fake = type(sys)("ofl_opencv_fake_limiar")
    lmod_fake.gera_nowcast = _apply
    _injeta_backend(monkeypatch, "opencv", lmod_fake)
    monkeypatch.setattr(no, "MLST_BACKENDS_DISPONIVEIS", ["opencv"])
    monkeypatch.setattr(no.mp, "Pool", _PoolSerial)

    monkeypatch.setattr(sys, "argv",
                        _argv_operacional(lpth_db, lpth_cappi, tmp_path / "saida",
                                          "--operacional", "--limiar-dbz", "25"))

    assert no.CI_SAIDA_OK == no.main()
    # limiar de movimento padrão (20) abaixo do de chuva (25)
    assert [(25.0, 20.0)] == llst_limiares

    # limiar de movimento acima do de chuva: vira o de chuva
    llst_limiares.clear()
    monkeypatch.setattr(sys, "argv",
                        _argv_operacional(lpth_db, lpth_cappi, tmp_path / "saida2",
                                          "--operacional", "--limiar-dbz", "25",
                                          "--limiar-movimento-dbz", "30"))

    assert no.CI_SAIDA_OK == no.main()
    assert [(25.0, 25.0)] == llst_limiares

    ldct_r = __import__("json").loads((tmp_path / "saida2" / "referencia.json").read_text())
    assert 25.0 == ldct_r["limiar_movimento_dbz"]

# < passo nominal >----------------------------------------------------------------------

def test_calcula_intervalos_relativos():
    assert (1.0, 1.3, 0.7) == no.calcula_intervalos_relativos([0, 600, 1380, 1800])
    assert () == no.calcula_intervalos_relativos([100])

# -------------------------------------------------------------------------------------
def test_main_serie_irregular_passo_nominal_e_intervalos(tmp_path, monkeypatch, desenhos):
    # intervalos de 600, 780 e 420 s (dentro da tolerância): o passo da
    # previsão continua 10 min (antes: o último intervalo arredondado, 7)
    llst_ts = [CI_T0_OPER, CI_T0_OPER + 600, CI_T0_OPER + 1380, CI_T0_OPER + 1800]
    lpth_db = _make_catalog_operacional(tmp_path, llst_ts)
    lpth_cappi = _make_cappi_nwc(tmp_path, "nwc400v2", "STI", 400, llst_ts)

    llst_intervalos = []

    def _apply(f_refl, ft_radar, **k):
        llst_intervalos.append(k["ft_intervalos_relativos"])
        return obc.ResultadoNowcast(np.full((k["fi_num_passos"],) + f_refl.shape[1:], 40.0),
                                    None, {})

    lmod_fake = type(sys)("ofl_opencv_fake_intervalos")
    lmod_fake.gera_nowcast = _apply
    _injeta_backend(monkeypatch, "opencv", lmod_fake)
    monkeypatch.setattr(no, "MLST_BACKENDS_DISPONIVEIS", ["opencv"])
    monkeypatch.setattr(no.mp, "Pool", _PoolSerial)

    lpth_saida = tmp_path / "saida"
    monkeypatch.setattr(sys, "argv",
                        _argv_operacional(lpth_db, lpth_cappi, lpth_saida, "--operacional"))

    assert no.CI_SAIDA_OK == no.main()

    assert [(1.0, 1.3, 0.7)] == llst_intervalos
    assert [("opencv", 10), ("persistencia", 10)] == sorted(lt[:2] for lt in desenhos)

    ldct_r = __import__("json").loads((lpth_saida / "referencia.json").read_text())
    assert 10 == ldct_r["timestep_min"]

# < the end >----------------------------------------------------------------------------
