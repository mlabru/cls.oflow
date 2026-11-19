# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_run
testes de ofl_run.sh: catálogo inacessível é erro (rc 1, nunca criado nem
silenciado), catálogo sem pares gera aviso, e o cron pode chamá-lo direto:
sob o ambiente mínimo do cron a configuração vem do cls.env

2026.nov  mlabru  sem ofl_cron.sh/ofl_env.sh: o cron chama o ofl_run.sh
                  direto, configuração pelo cls.env

2026.nov  mlabru  falha de um par: processa_par retorna 1, ofl_run.sh sai com 1
                  sem heartbeat (os outros pares seguem); heartbeat no sucesso

2026.nov  mlabru  modo operacional: catálogo de teste com cappi_products;
                  --ultima-entrada, marcador last_input_, código 2 (série
                  inválida) e histórico de previsões (--historico-previsoes)

2026.nov  mlabru  executa_optical_flow passa --target ao oflMain.py

2026.out  mlabru  GIF montado (mosaico) na rotação e no aviso de erro

2026.out  mlabru  OFL_RUN_NO_MAIN (ofl_run.sh com main())

2026.out  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import getpass
import os
import pathlib
import shutil
import sqlite3
import subprocess
import time

# pytest
import pytest

# < constants >--------------------------------------------------------------------------

CS_ROOT = pathlib.Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("sqlite3") is None,
                                reason="bash/sqlite3 ausente")

# < helpers >----------------------------------------------------------------------------

def _catalog(fpth_db: pathlib.Path, flst_produtos: list) -> pathlib.Path:
    """
    cria um catálogo mínimo (cappi_products, radar_sites) com os CAPPIs
    dados: (radar, alcance, timestamp) = observado e pronto, ou
    (radar, alcance, timestamp, origin, status).
    """
    llst_linhas = []
    for lt_produto in flst_produtos:
        if 3 == len(lt_produto):
            lt_produto = lt_produto + ("observed", 2)
        llst_linhas.append(lt_produto)

    lcon = sqlite3.connect(fpth_db)
    lcon.execute("""CREATE TABLE cappi_products (radar TEXT, alcance INTEGER,
                    timestamp INTEGER, origin TEXT, status INTEGER)""")
    lcon.execute("CREATE TABLE radar_sites (radar TEXT)")
    lcon.executemany("INSERT INTO cappi_products VALUES (?, ?, ?, ?, ?)", llst_linhas)
    lcon.commit()
    lcon.close()

    return fpth_db

# -------------------------------------------------------------------------------------
def _ambiente_do_cron(fpth_tmp: pathlib.Path, fs_linhas_ofl: str) -> dict:
    """
    ambiente como o do cron (Debian): HOME/LOGNAME/SHELL e PATH=/usr/bin:/bin,
    sem USER, sem CLS_*/OFL_* exportadas. A configuração da máquina fica no
    cls.env padrão (HOME/.config/cls/cls.env): CLS_LIB/CLS_PYLIB do ambiente
    dos testes (conftest.py) + fs_linhas_ofl.
    """
    lpth_cls_env = fpth_tmp / "home/.config/cls/cls.env"
    lpth_cls_env.parent.mkdir(parents=True)
    lpth_cls_env.write_text(f'CLS_LIB="{os.environ["CLS_LIB"]}"\n'
                            f'CLS_PYLIB="{os.environ["CLS_PYLIB"]}"\n' + fs_linhas_ofl)

    return {"HOME": str(fpth_tmp / "home"), "LOGNAME": getpass.getuser(),
            "SHELL": "/bin/sh", "PATH": "/usr/bin:/bin"}

# -------------------------------------------------------------------------------------
def _run(fpth_tmp: pathlib.Path, fpth_db: pathlib.Path, fpth_venv: pathlib.Path = None) -> tuple:
    """
    roda ofl_run.sh com dados em fpth_tmp e retorna (rc, log da aplicação).
    sem fpth_venv, aponta OFL_VENV para um caminho inexistente (o ~/.venv da
    máquina não interfere no teste).
    """
    ldct_env = {lk: lv for lk, lv in os.environ.items()
                if not lk.startswith(("OFL_", "MET_"))}
    ldct_env.update({"OFL_PATH": str(fpth_tmp / "ofl"),
                     "OFL_CATALOG_DB": str(fpth_db),
                     "OFL_CAPPI_DIR": str(fpth_tmp / "cappi"),
                     "OFL_VENV": str(fpth_venv or fpth_tmp / "sem_venv")})

    lproc = subprocess.run(["bash", str(CS_ROOT / "ofl_run.sh")],
                           env=ldct_env, capture_output=True, text=True)

    return lproc.returncode, (fpth_tmp / "ofl/logs/ofl_main.log").read_text()

# < testes >-----------------------------------------------------------------------------

def test_catalogo_inexistente_e_erro_e_nao_e_criado(tmp_path):
    lpth_db = tmp_path / "nao" / "catalog.db"

    li_rc, ls_log = _run(tmp_path, lpth_db)

    assert 1 == li_rc
    assert "catálogo inexistente ou vazio" in ls_log
    assert not lpth_db.exists()

# -------------------------------------------------------------------------------------
def test_catalogo_vazio_de_0_bytes_e_erro(tmp_path):
    lpth_db = tmp_path / "catalog.db"
    lpth_db.touch()

    li_rc, ls_log = _run(tmp_path, lpth_db)

    assert 1 == li_rc
    assert "catálogo inexistente ou vazio" in ls_log

# -------------------------------------------------------------------------------------
def test_catalogo_sem_tabelas_e_erro(tmp_path):
    lpth_db = tmp_path / "catalog.db"
    lcon = sqlite3.connect(lpth_db)
    lcon.execute("CREATE TABLE x (a)")
    lcon.close()

    li_rc, ls_log = _run(tmp_path, lpth_db)

    assert 1 == li_rc
    assert "sem as tabelas cappi_products/radar_sites" in ls_log

# -------------------------------------------------------------------------------------
def test_catalogo_sem_pares_gera_aviso(tmp_path):
    lpth_db = _catalog(tmp_path / "catalog.db", [])

    li_rc, ls_log = _run(tmp_path, lpth_db)

    assert 0 == li_rc
    assert "[warn]: nenhum par radar/alcance" in ls_log
    assert "varredura concluída (0 pares)" in ls_log

# -------------------------------------------------------------------------------------
def test_conta_pares_e_registra_caminho_do_catalogo(tmp_path):
    # volume antigo: processa_par descarta pela idade, sem rodar o python.
    # Interpolado e falho não contam como par (MNS)
    lpth_db = _catalog(tmp_path / "catalog.db", [("CGU", 250, 1000), ("PCO", 400, 1000),
                                                 ("MNS", 250, 1000, "interpolated", 2),
                                                 ("MNS", 400, 1000, "observed", 3)])

    li_rc, ls_log = _run(tmp_path, lpth_db)

    assert 0 == li_rc
    assert f"catálogo={lpth_db}" in ls_log
    assert "varredura concluída (2 pares)" in ls_log

# -------------------------------------------------------------------------------------
def test_entrada_antiga_loga_em_utc_e_idade(tmp_path):
    # volume = 1970-01-01 00:16:40 UTC: idade em dias, limite padrão de 2 h
    lpth_db = _catalog(tmp_path / "catalog.db", [("CGU", 250, 1000)])

    li_rc, ls_log = _run(tmp_path, lpth_db)

    assert 0 == li_rc
    assert ("[warn]: última entrada muito antiga para CGU_250 (entrada=1000"
            " = 1970-01-01 00:16:40 UTC, idade ") in ls_log
    assert " > limite 2h00min)." in ls_log

# -------------------------------------------------------------------------------------
def test_formata_duracao(tmp_path):
    ldct_env = {lk: lv for lk, lv in os.environ.items()
                if not lk.startswith(("OFL_", "MET_"))}
    ldct_env["OFL_PATH"] = str(tmp_path / "ofl")

    ls_cmd = (f'source "{CS_ROOT / "ofl_common.sh"}"; '
              'for s in 0 59 2700 7200 69900 183900; do formata_duracao $s; echo; done')
    lproc = subprocess.run(["bash", "-c", ls_cmd], env=ldct_env, capture_output=True, text=True)

    assert ["0min", "0min", "45min", "2h00min", "19h25min", "2d03h05min"] == lproc.stdout.split()

# -------------------------------------------------------------------------------------
def test_gera_gifs_com_falha_marca_backends_e_mosaico_e_rotaciona(tmp_path):
    ldct_env = {lk: lv for lk, lv in os.environ.items()
                if not lk.startswith(("OFL_", "MET_"))}
    ldct_env["OFL_PATH"] = str(tmp_path / "ofl")

    lpth_assets = tmp_path / "ofl/data/assets"
    lpth_assets.mkdir(parents=True)
    (lpth_assets / "no_cast.gif").write_bytes(b"aviso")

    lpth_out = tmp_path / "ofl/data/output"
    lpth_out.mkdir(parents=True)
    (lpth_out / "CGU_250_now_mosaico.gif").write_bytes(b"anterior")

    ls_cmd = (f'source "{CS_ROOT / "ofl_common.sh"}"; mkdir -p "$OFL_LOGS"; '
              "gera_gifs CGU_250 1")
    lproc = subprocess.run(["bash", "-c", ls_cmd], env=ldct_env, capture_output=True, text=True)

    assert 0 == lproc.returncode, lproc.stderr
    for ls_gif in ("opencv", "pysteps", "rainymotion", "mosaico"):
        assert b"aviso" == (lpth_out / f"CGU_250_now_{ls_gif}.gif").read_bytes()
    # o "now" anterior do montado virou "prv"
    assert b"anterior" == (lpth_out / "CGU_250_prv_mosaico.gif").read_bytes()

# -------------------------------------------------------------------------------------
def test_sem_asset_na_arvore_de_dados_usa_o_do_repositorio(tmp_path):
    # árvore de dados nova, sem data/assets/no_cast.gif
    ldct_env = {lk: lv for lk, lv in os.environ.items()
                if not lk.startswith(("OFL_", "MET_"))}
    ldct_env["OFL_PATH"] = str(tmp_path / "ofl")

    ls_cmd = f'source "{CS_ROOT / "ofl_common.sh"}"; caminho_gif_sem_previsao'
    lproc = subprocess.run(["bash", "-c", ls_cmd], env=ldct_env, capture_output=True, text=True)

    assert 0 == lproc.returncode, lproc.stderr
    lpth_gif = pathlib.Path(lproc.stdout.strip())
    assert CS_ROOT / "data/assets/no_cast.gif" == lpth_gif
    assert lpth_gif.is_file()

# -------------------------------------------------------------------------------------
def _python_falso(fpth_tmp: pathlib.Path, fi_codigo_saida: int=0) -> tuple:
    """
    python3 falso para pôr no PATH: acrescenta os argumentos de cada chamada
    (uma linha por chamada; a 1a é a do oflMain.py) e sai com fi_codigo_saida.

    :returns: (diretório bin, arquivo onde os argumentos são gravados)
    """
    lpth_bin = fpth_tmp / "bin"
    lpth_bin.mkdir(exist_ok=True)
    lpth_args = fpth_tmp / "args.txt"
    lpth_py = lpth_bin / "python3"
    lpth_py.write_text(f'#!/bin/sh\necho "$@" >> "{lpth_args}"\nexit {fi_codigo_saida}\n')
    lpth_py.chmod(0o755)

    return lpth_bin, lpth_args

# -------------------------------------------------------------------------------------
def _env_com_python_falso(fpth_tmp: pathlib.Path, fpth_bin: pathlib.Path,
                          fpth_db: pathlib.Path=None, fb_verify: bool=False) -> dict:
    """
    ambiente limpo (sem OFL_/MET_ da máquina), com o python3 falso no PATH,
    idade sem limite e, opcionalmente, catálogo e OFL_VERIFY.
    """
    ldct_env = {lk: lv for lk, lv in os.environ.items()
                if not lk.startswith(("OFL_", "MET_"))}
    ldct_env["OFL_PATH"] = str(fpth_tmp / "ofl")
    ldct_env["OFL_AGE_MAX_SECS"] = "0"
    ldct_env["PATH"] = f"{fpth_bin}:{ldct_env['PATH']}"

    if fpth_db is not None:
        ldct_env["OFL_CATALOG_DB"] = str(fpth_db)

    if fb_verify:
        ldct_env["OFL_VERIFY"] = "true"

    return ldct_env

# -------------------------------------------------------------------------------------
def _executa_funcoes(fdct_env: dict, fs_comandos: str) -> subprocess.CompletedProcess:
    """
    faz o source do ofl_common.sh, cria a árvore de dados e roda os comandos.
    """
    ls_cmd = (f'source "{CS_ROOT / "ofl_common.sh"}"; '
              'mkdir -p "$OFL_LOGS" "$OFL_OUT" "$OFL_STATE" "$OFL_TEMP"; ' + fs_comandos)

    return subprocess.run(["bash", "-c", ls_cmd], env=fdct_env, capture_output=True, text=True)

# -------------------------------------------------------------------------------------
def test_executa_optical_flow_passa_a_ultima_entrada_ao_oflmain(tmp_path):
    # o oflMain.py tem de processar EXATAMENTE a entrada que vai para o marcador
    lpth_bin, lpth_args = _python_falso(tmp_path)
    ldct_env = _env_com_python_falso(tmp_path, lpth_bin)

    lproc = _executa_funcoes(ldct_env, "executa_optical_flow CGU 250 CGU_250 1792419023")

    assert 0 == lproc.returncode, lproc.stderr
    llst_args = lpth_args.read_text().splitlines()[0].split()
    assert "1792419023" == llst_args[llst_args.index("--ultima-entrada") + 1]
    assert "36" == llst_args[llst_args.index("--limiar-dbz") + 1]
    assert "20" == llst_args[llst_args.index("--limiar-movimento-dbz") + 1]
    assert "--verify" not in llst_args

# -------------------------------------------------------------------------------------
def test_executa_optical_flow_com_verify_passa_o_historico(tmp_path):
    lpth_bin, lpth_args = _python_falso(tmp_path)
    ldct_env = _env_com_python_falso(tmp_path, lpth_bin, fb_verify=True)

    lproc = _executa_funcoes(ldct_env, "executa_optical_flow CGU 250 CGU_250 1792419023")

    assert 0 == lproc.returncode, lproc.stderr
    llst_args = lpth_args.read_text().splitlines()[0].split()
    assert "--verify" in llst_args
    assert (str(tmp_path / "ofl/data/state/hist_CGU_250") ==
            llst_args[llst_args.index("--historico-previsoes") + 1])

# -------------------------------------------------------------------------------------
@pytest.mark.parametrize("fi_codigo_saida, fb_avanca", [(0, True), (2, True), (1, False)])
def test_marcador_avanca_no_sucesso_e_na_serie_invalida(tmp_path, fi_codigo_saida, fb_avanca):
    # 2 = série inválida (definitivo: avança); 1 = erro (passageiro: tenta de novo)
    lpth_db = _catalog(tmp_path / "catalog.db", [("CGU", 250, 1000), ("CGU", 250, 1600),
                                                 ("CGU", 250, 2200, "interpolated", 2)])
    lpth_bin, lpth_args = _python_falso(tmp_path, fi_codigo_saida)
    ldct_env = _env_com_python_falso(tmp_path, lpth_bin, lpth_db)

    lproc = _executa_funcoes(ldct_env, "processa_par CGU 250")

    # falha do par (rc 1) chega ao ofl_run.sh; série inválida não é falha
    assert (0 if fb_avanca else 1) == lproc.returncode, lproc.stderr
    # a última entrada é o observado mais novo (o interpolado é ignorado)
    llst_args = lpth_args.read_text().splitlines()[0].split()
    assert "1600" == llst_args[llst_args.index("--ultima-entrada") + 1]

    lpth_marcador = tmp_path / "ofl/data/state/last_input_CGU_250"
    if fb_avanca:
        assert "1600" == lpth_marcador.read_text().strip()
    else:
        assert not lpth_marcador.exists()

    # sem previsão: os GIFs "now" recebem o aviso (cópia do repositório)
    if 0 != fi_codigo_saida:
        lpth_gif = tmp_path / "ofl/data/output/CGU_250_now_opencv.gif"
        assert (CS_ROOT / "data/assets/no_cast.gif").read_bytes() == lpth_gif.read_bytes()

# < códigos de saída e heartbeat >-------------------------------------------------------

def _heartbeat(fpth_tmp: pathlib.Path) -> pathlib.Path:
    return fpth_tmp / "ofl/data/state/ofl_run.ok"

# -------------------------------------------------------------------------------------
def _run_com_python_falso(fpth_tmp: pathlib.Path, fpth_db: pathlib.Path,
                          fs_corpo_python: str) -> tuple:
    """
    roda o ofl_run.sh inteiro com um python3 falso (corpo sh fs_corpo_python)
    e sem limite de idade; retorna (rc, log da aplicação)
    """
    lpth_bin = fpth_tmp / "bin"
    lpth_bin.mkdir(exist_ok=True)
    lpth_py = lpth_bin / "python3"
    lpth_py.write_text("#!/bin/sh\n" + fs_corpo_python)
    lpth_py.chmod(0o755)

    ldct_env = _env_com_python_falso(fpth_tmp, lpth_bin, fpth_db)
    ldct_env["OFL_CAPPI_DIR"] = str(fpth_tmp / "cappi")
    ldct_env["OFL_VENV"] = str(fpth_tmp / "sem_venv")

    lproc = subprocess.run(["bash", str(CS_ROOT / "ofl_run.sh")],
                           env=ldct_env, capture_output=True, text=True)

    return lproc.returncode, (fpth_tmp / "ofl/logs/ofl_main.log").read_text()

# -------------------------------------------------------------------------------------
def test_execucao_bem_sucedida_grava_heartbeat(tmp_path):
    lpth_db = _catalog(tmp_path / "catalog.db", [])

    li_rc, _ = _run(tmp_path, lpth_db)

    assert 0 == li_rc
    # "<epoch> <ISO UTC>"
    ls_epoch, ls_iso = _heartbeat(tmp_path).read_text().split()
    assert abs(time.time() - int(ls_epoch)) < 120
    assert ls_iso.endswith("Z")

# -------------------------------------------------------------------------------------
def test_catalogo_com_erro_nao_grava_heartbeat(tmp_path):
    li_rc, _ = _run(tmp_path, tmp_path / "nao" / "catalog.db")

    assert 1 == li_rc
    assert not _heartbeat(tmp_path).exists()

# -------------------------------------------------------------------------------------
def test_par_com_falha_sai_1_sem_heartbeat_e_os_outros_seguem(tmp_path):
    # PCO falha (oflMain.py rc 1); CGU dá certo e tem o marcador avançado
    lpth_db = _catalog(tmp_path / "catalog.db", [("CGU", 250, 1000), ("PCO", 400, 1000)])

    li_rc, ls_log = _run_com_python_falso(
        tmp_path, lpth_db, 'case "$*" in *"-r PCO"*) exit 1 ;; esac\nexit 0\n')

    assert 1 == li_rc
    assert "[error]: 1 de 2 pares falharam" in ls_log
    assert not _heartbeat(tmp_path).exists()
    assert "1000" == (tmp_path / "ofl/data/state/last_input_CGU_250").read_text().strip()
    assert not (tmp_path / "ofl/data/state/last_input_PCO_400").exists()

# -------------------------------------------------------------------------------------
def test_serie_invalida_nao_e_falha(tmp_path):
    # rc 2 do oflMain.py (série com buraco) = execução bem sucedida
    lpth_db = _catalog(tmp_path / "catalog.db", [("CGU", 250, 1000)])

    li_rc, ls_log = _run_com_python_falso(tmp_path, lpth_db, "exit 2\n")

    assert 0 == li_rc
    assert "pares falharam" not in ls_log
    assert _heartbeat(tmp_path).is_file()

# -------------------------------------------------------------------------------------
def test_ativa_virtualenv(tmp_path):
    # venv falso: bin/activate põe bin/ (com um python3 falso) no início do PATH
    lpth_venv = tmp_path / "venv"
    (lpth_venv / "bin").mkdir(parents=True)
    (lpth_venv / "bin/activate").write_text(f'export PATH="{lpth_venv}/bin:$PATH"\n')
    lpth_py = lpth_venv / "bin/python3"
    lpth_py.write_text("#!/bin/sh\nexit 0\n")
    lpth_py.chmod(0o755)

    lpth_db = _catalog(tmp_path / "catalog.db", [])

    li_rc, ls_log = _run(tmp_path, lpth_db, lpth_venv)

    assert 0 == li_rc
    assert f"python3={lpth_py}" in ls_log
    assert "virtualenv inexistente" not in ls_log

# -------------------------------------------------------------------------------------
def test_sem_virtualenv_avisa_e_segue(tmp_path):
    lpth_db = _catalog(tmp_path / "catalog.db", [])

    li_rc, ls_log = _run(tmp_path, lpth_db)

    assert 0 == li_rc
    assert "[warn]: virtualenv inexistente" in ls_log

# -------------------------------------------------------------------------------------
def test_cron_chama_o_ofl_run_direto_sob_ambiente_minimo(tmp_path):
    # o crontab chama o ofl_run.sh direto; a configuração desta máquina vem
    # só do cls.env (seção 25.oflow), como em produção
    lpth_db = _catalog(tmp_path / "catalog.db", [("CGU", 250, 1000)])
    ldct_env = _ambiente_do_cron(tmp_path,
                                 f'OFL_PATH="${{OFL_PATH:-{tmp_path / "ofl"}}}"\n'
                                 f'CLS_DBASE_FILE="{lpth_db}"\n'
                                 f'CLS_CAPPI_DIR="{tmp_path / "cappi"}"\n'
                                 f'OFL_VENV="{tmp_path / "sem_venv"}"\n')

    lproc = subprocess.run(["/bin/bash", str(CS_ROOT / "ofl_run.sh")],
                           env=ldct_env, capture_output=True, text=True)

    assert 0 == lproc.returncode, lproc.stdout + lproc.stderr
    ls_log = (tmp_path / "ofl/logs/ofl_main.log").read_text()
    assert f"catálogo={lpth_db}" in ls_log
    assert "varredura concluída (1 pares)" in ls_log
    assert (tmp_path / "ofl/data/state/ofl_run.ok").is_file()

# -------------------------------------------------------------------------------------
def test_no_main_carrega_as_funcoes_sem_executar(tmp_path):
    ldct_env = {lk: lv for lk, lv in os.environ.items()
                if not lk.startswith(("OFL_", "MET_"))}
    ldct_env.update({"OFL_PATH": str(tmp_path / "ofl"), "OFL_RUN_NO_MAIN": "true"})

    lproc = subprocess.run(["bash", "-c", f'source "{CS_ROOT / "ofl_run.sh"}"; '
                                          "type -t main processa_todos_os_pares"],
                           env=ldct_env, capture_output=True, text=True)

    assert 0 == lproc.returncode, lproc.stderr
    assert ["function", "function"] == lproc.stdout.split()
    # nada criado: nem a árvore de dados, nem log, nem lock
    assert not (tmp_path / "ofl").exists()

# < the end >----------------------------------------------------------------------------
