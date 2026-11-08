#!/usr/bin/env bash
#
# Centro Logístico de Simulação Meteorológica
# Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo
#
# ofl_cron.sh
# ponto de entrada do cron. O cron roda os jobs com um ambiente mínimo (sem
# o PATH e às vezes sem o HOME do usuário, e sem ler .bashrc/.profile). Este
# script só normaliza esse ambiente, lê o ofl_env.sh local (opcional) e
# entrega a execução ao ofl_run.sh.
#
# crontab -e (a cada 5 minutos):
#   */5 * * * * /caminho/do/repositorio/ofl_cron.sh
#
# 2026.out  mlabru  cabeçalho comum (normalização com 21.mvol/27.nowcast)
#
# 2026.set  mlabru  comentários revistos.
#
# 2026.ago  mlabru  initial version (Linux/Bash)

# depends on: bash, ofl_env.sh (opcional), ofl_run.sh

set -euo pipefail

# USER/HOME/PATH mínimos, para que sqlite3 e python3 sejam achados como numa
# sessão interativa
export USER="${USER:-$(id -un)}"
export HOME="${HOME:-/home/${USER}}"
export PATH="/usr/local/bin:/usr/bin:/bin:${PATH:-}"

# diretório deste script (independe de onde o cron o chama)
CS_DIRETORIO_CRON="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ambiente local opcional (caminhos desta máquina: OFL_CATALOG_DB,
# OFL_CAPPI_DIR, OFL_PATH, ...). "set -a" exporta tudo o que o arquivo
# atribuir. Modelo: ofl_env.sh.example
CS_ARQUIVO_AMBIENTE="${CS_DIRETORIO_CRON}/ofl_env.sh"

if [ -f "${CS_ARQUIVO_AMBIENTE}" ]; then
    set -a
    # shellcheck source=/dev/null
    source "${CS_ARQUIVO_AMBIENTE}"
    set +a
fi

# "exec" substitui este processo pelo ofl_run.sh (o código de saída dele vira
# o deste). Chamado via bash para não depender do bit de execução.
exec bash "${CS_DIRETORIO_CRON}/ofl_run.sh"

# < the end >--------------------------------------------------------------------------
