#!/usr/bin/env bash
#
# Centro Logístico de Simulação Meteorológica
# Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo
#
# ofl_run.sh
# uma passada do nowcast: para cada par radar/alcance do catálogo, gera o
# optical flow e os GIFs se houver volume observado novo (ver processa_par em
# ofl_common.sh), e termina. A repetição fica por conta do cron (ofl_cron.sh).
#
# só uma execução por vez: se a anterior ainda estiver rodando (lock de
# instância OFL_INSTANCE_LOCK), esta sai em silêncio com código 0.
#
# códigos de saída: 0 = ok (inclusive "nada a fazer"); 1 = catálogo
# inacessível/inválido ou falha ao consultá-lo.
#
# ATENÇÃO: chamado pelo ambiente de teste (21.mvol/04.dvl/tst_env/
# tst_cycle.sh) por este nome e sem argumentos. Não renomear.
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

# depends on: ofl_common.sh, python3, sqlite3, flock, timeout

set -euo pipefail

# < configuração + funções >-----------------------------------------------------------

CS_DIRETORIO_RUN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ofl_common.sh
source "${CS_DIRETORIO_RUN}/ofl_common.sh"

# -------------------------------------------------------------------------------------
# processa todos os pares do catálogo, no máximo OFL_MAX_PARES_EM_PARALELO
# ao mesmo tempo (cada processa_par roda em background). É seguro rodar
# vários juntos: cada par tem o próprio lock.
#
# retorna 1 se a consulta ao catálogo falhar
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
        return 1
    fi

    local li_num_pares=0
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
            wait -n
            li_em_execucao=$(( li_em_execucao - 1 ))
        fi
    done <<< "${ls_pares}"

    # espera os que ainda estão rodando
    wait

    if (( 0 == li_num_pares )); then
        # logger
        log "[warn]: nenhum par radar/alcance em ${OFL_CATALOG_DB}."
    fi

    # logger
    log "[info]: varredura concluída (${li_num_pares} pares)."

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
# drive app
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

    # varredura dos pares
    if ! processa_todos_os_pares; then
        # quit
        exit 1
    fi

    # logger
    log "[info]: execução concluída."

} # main

# < main >-----------------------------------------------------------------------------

# permite carregar as funções acima sem executar o main (testes)
[ "${OFL_RUN_NO_MAIN:-false}" = true ] && return 0

main

# < the end >--------------------------------------------------------------------------
