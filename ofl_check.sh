#!/usr/bin/env bash
#
# Centro Logístico de Simulação Meteorológica
# Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo
#
# ofl_check.sh
# verificação EXTERNA do 25.oflow para monitoramento: confere a idade do
# heartbeat de sucesso que o ofl_run.sh grava ao fim de cada execução bem
# sucedida (cls_heartbeat).  Existe porque o cron só registra as falhas no
# próprio .err: se ele parar (cron removido, host caído, lock preso) ou
# passar a falhar sempre (ex.: um par com oflMain.py quebrado), ninguém fica
# sabendo até alguém ler os logs.  Não depende do cron estar rodando.
#
# heartbeat OFL_RUN_OK_FILE:
# - ausente ou ilegível (o ofl_run.sh nunca terminou bem) -> UNKNOWN  (3)
# - mais velho que OFL_CHECK_MAX_AGE_MIN minutos         -> CRITICAL (2)
# - senão                                                -> OK       (0)
# saída de uma linha no formato dos plugins do Nagios (como o vol_check.sh
# do 21.mvol e o g19_check.sh do 23.goes).
#
# uso: ofl_check.sh
#   ex.: */10 * * * * bash <OFL_ROOT>/ofl_check.sh > /dev/null || <notificar>
#
# 2026.nov  mlabru  initial version (Linux/Bash)

# depends on: bash, coreutils, ofl_cfg.sh (cls.env; cls_common.sh: cls_check_heartbeat)

set -euo pipefail

# < configuração >---------------------------------------------------------------------

# diretório deste script (para localizar ofl_cfg.sh)
CS_DIRETORIO_CHECK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# variáveis de configuração (e cls.env/cls_common.sh: o OFL_PATH desta
# máquina vem do cls.env, o mesmo que o ofl_run.sh lê). Só o ofl_cfg.sh: o
# ofl_common.sh não é necessário e o log da aplicação não é tocado
# shellcheck source=ofl_cfg.sh
source "${CS_DIRETORIO_CHECK}/ofl_cfg.sh"

# códigos de saída (plugins do Nagios)
readonly CI_SAIDA_OK=0
readonly CI_SAIDA_CRITICAL=2
readonly CI_SAIDA_UNKNOWN=3

# -------------------------------------------------------------------------------------
# rótulo do código de saída
#
# uso: rotulo_do_estado <código>
#
rotulo_do_estado()
{
    case "$1" in
        "${CI_SAIDA_OK}")       echo "OK" ;;
        "${CI_SAIDA_CRITICAL}") echo "CRITICAL" ;;
        *)                      echo "UNKNOWN" ;;
    esac

} # rotulo_do_estado

# -------------------------------------------------------------------------------------
# fluxo principal:
#   1. confere o heartbeat (cls_check_heartbeat);
#   2. escreve uma linha e sai com o código dele.
#
main()
{
    local li_codigo=0
    local ls_mensagem

    ls_mensagem="$(cls_check_heartbeat ofl_run "${OFL_RUN_OK_FILE}" "${OFL_CHECK_MAX_AGE_MIN}")" || \
        li_codigo=$?

    # cls_check_heartbeat só devolve 0, 2 ou 3; qualquer outro vira UNKNOWN
    if (( CI_SAIDA_OK != li_codigo && CI_SAIDA_CRITICAL != li_codigo )); then
        li_codigo="${CI_SAIDA_UNKNOWN}"
    fi

    echo "$(rotulo_do_estado "${li_codigo}"): ${ls_mensagem}"

    exit "${li_codigo}"

} # main

# < main >-----------------------------------------------------------------------------

# permite carregar as funções acima sem executar o main (testes)
[ "${OFL_CHECK_NO_MAIN:-false}" = true ] && return 0

main

# < the end >--------------------------------------------------------------------------
