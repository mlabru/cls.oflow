#!/usr/bin/env bash
#
# Centro Logístico de Simulação Meteorológica
# Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo
#
# ofl_run.sh
# uma passada do nowcast: para cada par radar/alcance do catálogo, gera o
# optical flow e os GIFs se houver volume observado novo (ver processa_par em
# ofl_common.sh), e termina. A repetição fica por conta do cron, que o chama
# direto (como o vol_sync.sh do 21.mvol):
#   */5 * * * * bash <OFL_ROOT>/ofl_run.sh
# o ambiente mínimo do cron basta: USER/HOME têm reserva no ofl_cfg.sh, o
# PATH padrão (/usr/bin:/bin) acha sqlite3/flock/timeout, o python3 vem do
# virtualenv (ativa_virtualenv) e as configurações desta máquina (OFL_*,
# CLS_*) vêm do cls.env.
#
# só uma execução por vez: se a anterior ainda estiver rodando (lock de
# instância OFL_INSTANCE_LOCK), esta sai em silêncio com código 0.
#
# códigos de saída: 0 = ok (inclusive "nada a fazer" e série inválida);
# 1 = catálogo inacessível/inválido, falha ao consultá-lo, ou algum par
# falhou (oflMain.py com erro/timeout) -- os demais pares são processados
# do mesmo jeito. Só a execução com código 0 grava o heartbeat
# OFL_RUN_OK_FILE (cls_heartbeat), que o ofl_check.sh confere.
#
# ATENÇÃO: chamado pelo ambiente de teste (cls.test/
# tst_cycle.sh) por este nome e sem argumentos. Não renomear.
#
# 2026.nov  mlabru  alvo direto do cron: saem o ofl_cron.sh e o ofl_env.sh
#                   (configuração local no cls.env, seção 25.oflow)
#
# 2026.nov  mlabru  robustez, como no 21.mvol: falha de um par -> código 1 (era
#                   [error] no log e código 0); heartbeat OFL_RUN_OK_FILE no
#                   fim de toda execução bem sucedida (ofl_check.sh)
#
# 2026.nov  mlabru  pares lidos de cappi_products (modo operacional, ver
#                   ofl_common.sh)
#
# 2026.out  mlabru  normalização com 21.mvol/27.nowcast: corpo do topo em
#                   main() + OFL_RUN_NO_MAIN (carregar sem executar, nos
#                   testes); nível [error] (era [erro]); cabeçalho comum
#
# 2026.out  mlabru  nomes em português; laço de pares com cláusulas de guarda.
#
# 2026.set  mlabru  removido o download via SFTP -- não há mais .mvol a
#                   baixar; a varredura passou a ser dos pares (radar,
#                   alcance) do catálogo SQLite.
#
# 2026.ago  mlabru  initial version (Bash/Linux)

# depends on: ofl_common.sh (cls_common.sh: cls_heartbeat), python3, sqlite3,
#             flock, timeout

set -euo pipefail

# < configuração + funções >-----------------------------------------------------------

CS_DIRETORIO_RUN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ofl_common.sh
source "${CS_DIRETORIO_RUN}/ofl_common.sh"

# resultado de processa_todos_os_pares
readonly CI_VARREDURA_OK=0
readonly CI_VARREDURA_SEM_CATALOGO=1
readonly CI_VARREDURA_PAR_FALHOU=2

# -------------------------------------------------------------------------------------
# processa todos os pares do catálogo, no máximo OFL_MAX_PARES_EM_PARALELO
# ao mesmo tempo (cada processa_par roda em background). É seguro rodar
# vários juntos: cada par tem o próprio lock.
#
# retorna CI_VARREDURA_OK, CI_VARREDURA_SEM_CATALOGO (a consulta ao catálogo
# falhou) ou CI_VARREDURA_PAR_FALHOU (ao menos um par falhou; os outros
# foram processados assim mesmo)
#
processa_todos_os_pares()
{
    # logger
    log "[info]: varrendo pares radar/alcance catalogados..."

    # a lista é lida ANTES do laço: dentro de "< <(...)" uma falha do sqlite3
    # se perderia e pareceria uma lista vazia
    local ls_pares
    if ! ls_pares=$(lista_pares_catalogados); then
        # logger
        log "[error]: falha ao consultar o catálogo ${OFL_CATALOG_DB} (ver ${OFL_LOG_ERR})."
        # quit
        return "${CI_VARREDURA_SEM_CATALOGO}"
    fi

    local li_num_pares=0
    local li_num_falhas=0
    local li_em_execucao=0
    local ls_radar li_alcance

    while read -r ls_radar li_alcance; do
        # linha vazia (catálogo sem pares produz uma)
        if [ -z "${ls_radar}" ]; then
            continue
        fi

        li_num_pares=$(( li_num_pares + 1 ))

        processa_par "${ls_radar}" "${li_alcance}" &
        li_em_execucao=$(( li_em_execucao + 1 ))

        # limite atingido: espera algum terminar antes de disparar o próximo
        if (( li_em_execucao >= OFL_MAX_PARES_EM_PARALELO )); then
            wait -n || li_num_falhas=$(( li_num_falhas + 1 ))
            li_em_execucao=$(( li_em_execucao - 1 ))
        fi
    done <<< "${ls_pares}"

    # espera os que ainda estão rodando, um a um (um "wait" sem argumentos
    # sempre devolve 0 e perderia as falhas)
    while (( li_em_execucao > 0 )); do
        wait -n || li_num_falhas=$(( li_num_falhas + 1 ))
        li_em_execucao=$(( li_em_execucao - 1 ))
    done

    if (( 0 == li_num_pares )); then
        # logger
        log "[warn]: nenhum par radar/alcance em ${OFL_CATALOG_DB}."
    fi

    # logger
    log "[info]: varredura concluída (${li_num_pares} pares)."

    if (( li_num_falhas > 0 )); then
        # logger
        log "[error]: ${li_num_falhas} de ${li_num_pares} pares falharam (ver ${OFL_LOG_ERR})."
        # quit
        return "${CI_VARREDURA_PAR_FALHOU}"
    fi

    return "${CI_VARREDURA_OK}"

} # processa_todos_os_pares

# -------------------------------------------------------------------------------------
# lock de instância (descritor 200, mantido aberto até o fim do script):
# outra execução ainda rodando -> sai com 0
#
adquire_lock_de_instancia()
{
    exec 200>"${OFL_INSTANCE_LOCK}"
    if ! flock -n 200; then
        # logger
        log "[info]: nowcast já em execução (execução anterior); saindo."
        # quit
        exit 0
    fi

} # adquire_lock_de_instancia

# -------------------------------------------------------------------------------------
# fluxo principal:
#   1. árvore de dados, lock de instância, catálogo e virtualenv;
#   2. varredura dos pares (processa_todos_os_pares);
#   3. heartbeat de sucesso (OFL_RUN_OK_FILE), só se nenhum par falhou.
#
main()
{
    # cria a árvore de dados ANTES do primeiro log (que grava em OFL_LOGS) e
    # do lock (em OFL_STATE) -- numa raiz nova os dois falhariam
    mkdir -p "${OFL_BASE}" "${OFL_LOGS}" "${OFL_OUT}" "${OFL_STATE}" "${OFL_TEMP}"

    # logger
    log "-----------------------------------------------------------------"
    log "[info]: iniciando execução do nowcast (host=${OFL_HOST})..."

    # lock de instância
    adquire_lock_de_instancia

    # caminhos efetivos -- sob o cron podem ser diferentes da sessão interativa
    log "[info]: catálogo=${OFL_CATALOG_DB} cappi=${OFL_CAPPI_DIR}"

    # catálogo inacessível é erro (rc 1), não "nada a fazer"
    if ! valida_catalogo; then
        # quit
        exit 1
    fi

    # virtualenv ativado uma vez aqui; os processa_par em background herdam
    # o ambiente
    ativa_virtualenv

    # varredura dos pares (um par que falhou não interrompe os outros)
    local li_varredura=0
    processa_todos_os_pares || li_varredura=$?

    if (( CI_VARREDURA_OK != li_varredura )); then
        # sem heartbeat: o ofl_check.sh alerta se as falhas persistirem
        # quit
        exit 1
    fi

    # heartbeat de sucesso (conferido pelo ofl_check.sh)
    cls_heartbeat "${OFL_RUN_OK_FILE}"

    # logger
    log "[info]: execução concluída."

} # main

# < main >-----------------------------------------------------------------------------

# permite carregar as funções acima sem executar o main (testes)
[ "${OFL_RUN_NO_MAIN:-false}" = true ] && return 0

main

# < the end >--------------------------------------------------------------------------
