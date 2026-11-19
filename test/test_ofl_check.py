# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_check
verificador externo ofl_check.sh: idade do heartbeat do ofl_run.sh
(OFL_RUN_OK_FILE) -> OK (0), CRITICAL (2) ou UNKNOWN (3), numa linha no
formato dos plugins do Nagios. A gravação do heartbeat pelo ofl_run.sh é
testada em test_ofl_run.py.

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import getpass
import os
import pathlib
import shutil
import subprocess
import time

# pytest
import pytest

# < constants >--------------------------------------------------------------------------

CS_ROOT = pathlib.Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash ausente")

# < helpers >----------------------------------------------------------------------------

def _grava_heartbeat(fpth_tmp: pathlib.Path, fi_idade_s: int) -> None:
    """
    grava o heartbeat ("<epoch> <ISO UTC>", como o cls_heartbeat) com a idade dada
    """
    li_epoch = int(time.time()) - fi_idade_s
    ls_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(li_epoch))

    lpth = fpth_tmp / "ofl/data/state/ofl_run.ok"
    lpth.parent.mkdir(parents=True, exist_ok=True)
    lpth.write_text(f"{li_epoch} {ls_iso}\n")

# -------------------------------------------------------------------------------------
def _check(fpth_tmp: pathlib.Path, **kwargs) -> subprocess.CompletedProcess:
    """
    roda o ofl_check.sh com OFL_PATH em fpth_tmp (sem herdar OFL_* do shell)
    """
    ldct_env = {lk: lv for lk, lv in os.environ.items()
                if not lk.startswith(("OFL_", "MET_"))}
    ldct_env["OFL_PATH"] = str(fpth_tmp / "ofl")
    ldct_env.update(kwargs)

    return subprocess.run(["bash", str(CS_ROOT / "ofl_check.sh")],
                          env=ldct_env, capture_output=True, text=True)

# < testes >-----------------------------------------------------------------------------

def test_sem_heartbeat_e_unknown(tmp_path):
    lproc = _check(tmp_path)

    assert 3 == lproc.returncode, lproc.stderr
    assert lproc.stdout.startswith("UNKNOWN: ofl_run sem heartbeat")
    # o verificador não cria nada (nem a árvore de dados, nem log)
    assert not (tmp_path / "ofl").exists()

# -------------------------------------------------------------------------------------
def test_heartbeat_ilegivel_e_unknown(tmp_path):
    lpth = tmp_path / "ofl/data/state/ofl_run.ok"
    lpth.parent.mkdir(parents=True)
    lpth.write_text("lixo\n")

    lproc = _check(tmp_path)

    assert 3 == lproc.returncode
    assert lproc.stdout.startswith("UNKNOWN:")

# -------------------------------------------------------------------------------------
def test_heartbeat_recente_e_ok(tmp_path):
    _grava_heartbeat(tmp_path, 5 * 60)

    lproc = _check(tmp_path)

    assert 0 == lproc.returncode, lproc.stderr
    assert "OK: ofl_run ok há 5 min" == lproc.stdout.strip()

# -------------------------------------------------------------------------------------
def test_heartbeat_velho_e_critical(tmp_path):
    _grava_heartbeat(tmp_path, 31 * 60)

    lproc = _check(tmp_path)

    assert 2 == lproc.returncode
    assert lproc.stdout.startswith("CRITICAL: ofl_run sem sucesso há 31 min (máx 30;")

# -------------------------------------------------------------------------------------
def test_limite_configuravel(tmp_path):
    _grava_heartbeat(tmp_path, 31 * 60)

    lproc = _check(tmp_path, OFL_CHECK_MAX_AGE_MIN="60")

    assert 0 == lproc.returncode
    assert lproc.stdout.startswith("OK:")

# -------------------------------------------------------------------------------------
def test_le_o_ofl_path_do_cls_env_sob_o_cron(tmp_path):
    # OFL_PATH só no cls.env (como na produção): o heartbeat é procurado lá
    lpth_cls_env = tmp_path / "home/.config/cls/cls.env"
    lpth_cls_env.parent.mkdir(parents=True)
    lpth_cls_env.write_text(f'CLS_LIB="{os.environ["CLS_LIB"]}"\n'
                            f'CLS_PYLIB="{os.environ["CLS_PYLIB"]}"\n'
                            f'OFL_PATH="${{OFL_PATH:-{tmp_path / "ofl"}}}"\n')
    _grava_heartbeat(tmp_path, 60)

    # ambiente do cron: sem USER, sem CLS_*/OFL_* exportadas
    ldct_env = {"HOME": str(tmp_path / "home"), "LOGNAME": getpass.getuser(),
                "SHELL": "/bin/sh", "PATH": "/usr/bin:/bin"}
    lproc = subprocess.run(["/bin/bash", str(CS_ROOT / "ofl_check.sh")],
                           env=ldct_env, capture_output=True, text=True)

    assert 0 == lproc.returncode, lproc.stdout + lproc.stderr
    assert lproc.stdout.startswith("OK:")

# -------------------------------------------------------------------------------------
def test_no_main_carrega_as_funcoes_sem_executar(tmp_path):
    ldct_env = {lk: lv for lk, lv in os.environ.items()
                if not lk.startswith(("OFL_", "MET_"))}
    ldct_env.update({"OFL_PATH": str(tmp_path / "ofl"), "OFL_CHECK_NO_MAIN": "true"})

    lproc = subprocess.run(["bash", "-c", f'source "{CS_ROOT / "ofl_check.sh"}"; '
                                          "type -t main rotulo_do_estado"],
                           env=ldct_env, capture_output=True, text=True)

    assert 0 == lproc.returncode, lproc.stderr
    assert ["function", "function"] == lproc.stdout.split()

# < the end >----------------------------------------------------------------------------
