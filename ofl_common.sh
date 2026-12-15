# Centro Logístico de Simulação Meteorológica
# Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo
#
# ofl_common.sh
# funções usadas pelo ofl_run.sh. Faz o source do ofl_cfg.sh (achando-o
# pelo próprio diretório, qualquer que seja o cwd de quem chamou).
#
# sempre "source"ado -- nunca executado diretamente. Não liga "set -euo
# pipefail": quem faz o source já escolheu as próprias opções de shell.
#
# fluxo de um par radar/alcance (processa_par):
#
#   lock do par -> último volume observado (cappi_products) -> é novo? é
#   recente?
#     -> executa_optical_flow (oflMain.py --ultima-entrada: PNGs + .npy em
#        data/temp/<R>_<A>/)
#        ([OFL_VERIFY] o oflMain.py verifica/atualiza o histórico de
#        previsões em data/state/hist_<R>_<A>/)
#     -> gera_gifs (rotaciona now->prv, oflMakGIF.py, "sem previsão" onde faltar)
#     -> grava o marcador last_input_<R>_<A> (se deu certo ou se a série
#        é inválida)
#
# códigos de processa_par: 0 = ok ("nada a fazer" e série inválida
# incluídos); 1 = falha do par (consulta ao catálogo, ou oflMain.py com
# código diferente de 0 e de OFL_SAIDA_SEM_SERIE_VALIDA). processa_par roda
# em background e o ofl_run.sh o colhe com "wait -n || <conta a falha>" --
# sempre dentro de um "||": um "wait -n" solto que falhasse, com o "set -e"
# do ofl_run.sh, ABORTARIA a varredura inteira.
#
# 2026.nov  mlabru  processa_par retorna 1 na falha do par (o ofl_run.sh conta
#                   as falhas, sai com 1 e não grava o heartbeat); falha da
#                   consulta da última entrada é erro, não "nenhum CAPPI"
#
# 2026.nov  mlabru  verificação tardia de todos os leads: com OFL_VERIFY,
#                   --historico-previsoes data/state/hist_<R>_<A>/ (o
#                   oflMain.py guarda e verifica); removido o
#                   guarda_previsao_para_verificacao (state/prev_<R>_<A>/)
#
# 2026.nov  mlabru  executa_optical_flow passa --limiar-movimento-dbz
#                   (OFL_LIMIAR_MOVIMENTO_DBZ)
#
# 2026.nov  mlabru  executa_optical_flow passa --limiar-dbz (OFL_LIMIAR_CHUVA_DBZ)
#
# 2026.dez  mlabru  executa_oflmakgif chama o oflMakGIF.py com -a 0 (idade
#                   mínima dos frames): os frames recém-gravados não são mais
#                   descartados (pares de 250 km sempre com "sem previsão")
#
# 2026.nov  mlabru  modo operacional: pares e última entrada lidos de
#                   cappi_products (volumes observados prontos), oflMain.py
#                   com --ultima-entrada (a previsão parte do último volume
#                   observado, não do penúltimo); marcador last_input_<R>_<A>
#                   (era last_target_); código 2 do oflMain.py (série
#                   inválida) avança o marcador sem erro; com OFL_VERIFY, a
#                   previsão é guardada em data/state/prev_<R>_<A>/ e
#                   verificada na passada seguinte
#
# 2026.nov  mlabru  executa_optical_flow passa --target ao oflMain.py (o
#                   marcador grava exatamente o target processado); sem
#                   no_cast.gif em OFL_ASSETS, usa a cópia do repositório
#                   (caminho_gif_sem_previsao); a lib
#                   comum agora se chama cls_common.sh (era met_common.sh)
#
# 2026.out  mlabru  copia_gif_sem_previsao atômica (temporário + mv), para o
#                   dashboard nunca ler um GIF pela metade
# 2026.out  mlabru  rotação/aviso de "sem previsão" também no GIF montado
#                   (OFL_GIFS_POR_PAR)
#
# 2026.out  mlabru  normalização com 21.mvol/27.nowcast: nível [error] (era
#                   [erro]), cabeçalho comum, sem shebang (só "sourceado")
#
# 2026.out  mlabru  funções longas quebradas em funções de uma
#                   responsabilidade (cláusulas de guarda, um "return 0" por
#                   saída normal); nomes em português, minúsculos e
#                   snake_case; removido o source duplicado do met_common.sh
#
# 2026.out  mlabru  removida a fila do daemon (enqueue_proc_file/dequeue_file),
#                   sem uso desde a remoção do ofl_daemon.sh
#
# 2026.out  mlabru  check_log_size e o corpo do log() vêm do met_common.sh
#                   (comum aos projetos cls); o horário do log() passa a ser
#                   UTC, como os logs Python
#
# 2026.out  mlabru  apps/*.py chamados de OFL_LIB_DIR (código) em vez de
#                   relativos a OFL_PATH (dados); timeout em
#                   OFL_TIMEOUT_SECS; idade máxima 0 desliga o filtro de
#                   idade; com OFL_VERIFY=true o nowcast é verificado contra
#                   o target e o resultado acumulado em
#                   ${OFL_OUT}/<radar>_<alcance>_verify.jsonl.
#
# 2026.ago  mlabru  removido o download de .mvol via SFTP -- a conversão
#                   .mvol -> CAPPI já é feita pelo pipeline do
#                   27.nowcast/04.dvl, que cataloga tudo num SQLite
#                   (catalog.db). O processamento passou a ser por par
#                   (radar, alcance), consultando o catálogo.
#
# 2026.ago  mlabru  extraído de ofl_daemon.sh. Corrigida recursão infinita
#                   entre log()/check_log_size(): check_log_size() NÃO pode
#                   chamar log().

# depends on: bash, ofl_cfg.sh, sqlite3, flock, timeout
# shellcheck shell=bash

# diretório deste arquivo (o OFL_LIB_DIR só existe depois do source abaixo)
CS_DIRETORIO_COMMON="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# configuração (também traz cls_log/check_log_size do cls_common.sh)
# shellcheck source=ofl_cfg.sh
source "${CS_DIRETORIO_COMMON}/ofl_cfg.sh"

# < utilitários >----------------------------------------------------------------------

# -------------------------------------------------------------------------------------
# grava uma mensagem em OFL_LOG_APP (e na tela), com data/hora UTC; rotaciona
# os logs grandes demais (cls_log, do cls_common.sh)
#
# uso: log "[info]: mensagem"   (níveis usados: [info], [warn], [error])
#
log()
{
    cls_log "${OFL_LOG_APP}" "${OFL_LOG_ERR}" "$@"

} # log

# -------------------------------------------------------------------------------------
# escreve (sem quebra de linha) uma duração em segundos de forma legível:
# 2700 -> "45min", 69900 -> "19h25min", 183900 -> "2d03h05min"
#
# uso: formata_duracao <segundos>
#
formata_duracao()
{
    local li_segundos="$1"

    local li_dias=$(( li_segundos / 86400 ))
    local li_horas=$(( li_segundos % 86400 / 3600 ))
    local li_minutos=$(( li_segundos % 3600 / 60 ))

    if (( li_dias > 0 )); then
        printf '%dd%02dh%02dmin' "${li_dias}" "${li_horas}" "${li_minutos}"
        return 0
    fi

    if (( li_horas > 0 )); then
        printf '%dh%02dmin' "${li_horas}" "${li_minutos}"
        return 0
    fi

    printf '%dmin' "${li_minutos}"

} # formata_duracao

# -------------------------------------------------------------------------------------
# entra no diretório; se não conseguir, loga e ENCERRA o processo (exit 1)
#
# uso: muda_para_diretorio <diretório>
#
muda_para_diretorio()
{
    local ls_diretorio="$1"

    if ! cd "${ls_diretorio}"; then
        log "[error]: falha ao acessar ${ls_diretorio}"
        exit 1
    fi

} # muda_para_diretorio

# -------------------------------------------------------------------------------------
# ativa o virtualenv OFL_VENV (bibliotecas dos backends), se existir; senão
# avisa e segue com o python3 do sistema (o oflMain.py descarta, com aviso,
# cada backend cuja biblioteca faltar). Loga o python3 efetivo -- sob o cron
# ele pode ser diferente do da sessão interativa.
#
ativa_virtualenv()
{
    if [ -f "${OFL_VENV}/bin/activate" ]; then
        # shellcheck source=/dev/null
        source "${OFL_VENV}/bin/activate"
    else
        log "[warn]: virtualenv inexistente (${OFL_VENV}); usando python3 do sistema."
    fi

    log "[info]: python3=$(command -v python3 || echo 'ausente')"

} # ativa_virtualenv

# < catálogo (somente leitura) >--------------------------------------------------------
#
# todas as consultas usam "sqlite3 -readonly" (nunca cria um catálogo vazio
# num caminho errado) e mandam os erros para OFL_LOG_ERR -- nunca para
# /dev/null: um catálogo ausente não pode parecer "nenhum par".

# -------------------------------------------------------------------------------------
# filtro SQL dos CAPPIs que podem ser entrada do nowcast operacional: só
# volumes observados (não interpolados) já prontos (status 2 = DONE no
# 27.nowcast/cls.nowcast/apps/work/nwc_database.py). Mesmo critério de
# ofl_catalog.busca_entradas_operacionais.
#
OFL_SQL_CAPPI_OBSERVADO="origin='observed' AND status=2"

# -------------------------------------------------------------------------------------
# escreve os pares com ao menos um CAPPI observado pronto, um por linha:
# "<radar> <alcance>". Retorna != 0 se a consulta falhar
#
lista_pares_catalogados()
{
    sqlite3 -readonly -cmd ".timeout ${OFL_DB_TIMEOUT_MS}" -separator ' ' "${OFL_CATALOG_DB}" \
        "SELECT DISTINCT radar, alcance FROM cappi_products WHERE ${OFL_SQL_CAPPI_OBSERVADO}" \
        2>> "${OFL_LOG_ERR}"

} # lista_pares_catalogados

# -------------------------------------------------------------------------------------
# confere, antes da varredura, que o catálogo existe, não está vazio e tem as
# tabelas cappi_products e radar_sites. Loga o motivo e retorna 1 se não.
#
valida_catalogo()
{
    # inexistente ou vazio (ex.: 0 bytes, criado por engano por um sqlite3)
    if [ ! -s "${OFL_CATALOG_DB}" ]; then
        log "[error]: catálogo inexistente ou vazio: ${OFL_CATALOG_DB} (OFL_CATALOG_DB)."
        return 1
    fi

    local li_num_tabelas
    li_num_tabelas=$(sqlite3 -readonly -cmd ".timeout ${OFL_DB_TIMEOUT_MS}" "${OFL_CATALOG_DB}" \
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('cappi_products', 'radar_sites')" \
        2>> "${OFL_LOG_ERR}") || li_num_tabelas=""

    if [ "2" != "${li_num_tabelas}" ]; then
        log "[error]: catálogo ilegível ou sem as tabelas cappi_products/radar_sites: ${OFL_CATALOG_DB}."
        return 1
    fi

    return 0

} # valida_catalogo

# -------------------------------------------------------------------------------------
# escreve o timestamp (epoch UTC) do CAPPI observado pronto mais recente do
# par -- a última entrada do nowcast operacional; vazio se não houver
#
# uso: busca_ultima_entrada <radar> <alcance>
#
busca_ultima_entrada()
{
    local ls_radar="$1" li_alcance="$2"

    # aspas simples dobradas (escape do SQL). O radar vem do próprio
    # catálogo, mas escapar não custa nada.
    local ls_radar_escapado="${ls_radar//\'/\'\'}"

    sqlite3 -readonly -cmd ".timeout ${OFL_DB_TIMEOUT_MS}" "${OFL_CATALOG_DB}" \
        "SELECT MAX(timestamp) FROM cappi_products WHERE radar='${ls_radar_escapado}' AND alcance=${li_alcance} AND ${OFL_SQL_CAPPI_OBSERVADO}" \
        2>> "${OFL_LOG_ERR}"

} # busca_ultima_entrada

# < marcador da última entrada processada >---------------------------------------------
#
# data/state/last_input_<R>_<A> guarda a última entrada (volume observado)
# já processada -- é o que evita refazer o mesmo nowcast a cada passada do
# cron. (Até 2026.out era last_target_<R>_<A>, com o target da sequência.)

# -------------------------------------------------------------------------------------
# uso: caminho_marcador <prefixo>
#
caminho_marcador()
{
    echo "${OFL_STATE}/last_input_$1"

} # caminho_marcador

# -------------------------------------------------------------------------------------
# retorna 0 (verdadeiro) se a entrada ainda não foi processada
#
# uso: tem_entrada_nova <prefixo> <última entrada>
#
tem_entrada_nova()
{
    local ls_prefixo="$1" ls_entrada="$2"
    local ls_marcador
    ls_marcador=$(caminho_marcador "${ls_prefixo}")

    # nunca processou este par
    if [ ! -f "${ls_marcador}" ]; then
        return 0
    fi

    [ "${ls_entrada}" != "$(cat "${ls_marcador}")" ]

} # tem_entrada_nova

# -------------------------------------------------------------------------------------
# uso: grava_ultima_entrada <prefixo> <última entrada>
#
grava_ultima_entrada()
{
    echo "$2" > "$(caminho_marcador "$1")"

} # grava_ultima_entrada

# -------------------------------------------------------------------------------------
# retorna 0 (verdadeiro) se a entrada é mais velha que OFL_AGE_MAX_SECS
# (0 = sem limite: nunca é velha demais)
#
# uso: entrada_muito_antiga <última entrada>
#
entrada_muito_antiga()
{
    local li_entrada="$1"

    if (( 0 == OFL_AGE_MAX_SECS )); then
        return 1
    fi

    local li_idade=$(( $(date +%s) - li_entrada ))

    (( li_idade > OFL_AGE_MAX_SECS ))

} # entrada_muito_antiga

# -------------------------------------------------------------------------------------
# explica no log por que um par com dado velho foi ignorado: a última
# entrada em UTC e a idade comparada ao limite, ex.:
#   última entrada muito antiga para CGU_250 (entrada=... = 2026-06-15
#   17:00:00 UTC, idade 19h25min > limite 2h00min).
#
# uso: loga_entrada_muito_antiga <prefixo> <última entrada>
#
loga_entrada_muito_antiga()
{
    local ls_prefixo="$1" li_entrada="$2"

    local li_idade=$(( $(date +%s) - li_entrada ))
    local ls_data_utc
    ls_data_utc=$(date -u -d "@${li_entrada}" '+%Y-%m-%d %H:%M:%S')

    log "[warn]: última entrada muito antiga para ${ls_prefixo} (entrada=${li_entrada}" \
        "= ${ls_data_utc} UTC," \
        "idade $(formata_duracao "${li_idade}") > limite $(formata_duracao "${OFL_AGE_MAX_SECS}"))."

} # loga_entrada_muito_antiga

# < optical flow (oflMain.py) >--------------------------------------------------------

# -------------------------------------------------------------------------------------
# registra no log da aplicação por que o oflMain.py falhou (o detalhe do
# Python, ex. "CAPPI ausente", fica em OFL_LOG_ERR)
#
# uso: loga_falha_do_oflmain <prefixo> <código de saída>
#
loga_falha_do_oflmain()
{
    local ls_prefixo="$1" li_codigo_saida="$2"

    if (( 0 == li_codigo_saida )); then
        return 0
    fi

    # série de entrada inválida (buraco/volumes faltando): não é erro
    if (( OFL_SAIDA_SEM_SERIE_VALIDA == li_codigo_saida )); then
        log "[warn]: sem série de entrada válida para ${ls_prefixo}; ver ${OFL_LOG_ERR}."
        return 0
    fi

    # 124 = o "timeout" matou o processo
    if (( 124 == li_codigo_saida )); then
        log "[error]: oflMain.py excedeu ${OFL_TIMEOUT_SECS}s para ${ls_prefixo} (OFL_TIMEOUT_SECS)."
        return 0
    fi

    log "[error]: oflMain.py falhou para ${ls_prefixo} (rc=${li_codigo_saida}); ver ${OFL_LOG_ERR}."

} # loga_falha_do_oflmain

# -------------------------------------------------------------------------------------
# acrescenta o verify.json desta execução, em UMA linha, ao histórico
# data/output/<R>_<A>_verify.jsonl (o diretório temporário será apagado)
#
# uso: acumula_verificacao <prefixo> <diretório temporário>
#
acumula_verificacao()
{
    local ls_prefixo="$1" ls_diretorio_temporario="$2"
    local ls_verify_json="${ls_diretorio_temporario}/verify.json"
    local ls_historico="${OFL_OUT}/${ls_prefixo}_verify.jsonl"

    if [ ! -f "${ls_verify_json}" ]; then
        return 0
    fi

    mkdir -p "${OFL_OUT}"
    tr -d '\n' < "${ls_verify_json}" >> "${ls_historico}"
    echo >> "${ls_historico}"

} # acumula_verificacao

# -------------------------------------------------------------------------------------
# roda o oflMain.py para o par, no modo operacional: entradas = os 4 volumes
# observados que terminam em <última entrada>. Saída em
# data/temp/<prefixo>/<backend>/.
#
# a última entrada é passada explicitamente (--ultima-entrada): o
# oflMain.py processa EXATAMENTE a série cuja entrada vai para o marcador,
# mesmo que o 27.nowcast catalogue um volume novo no meio do caminho.
#
# com OFL_VERIFY=true, passa o histórico de previsões do par
# (data/state/hist_<prefixo>/, ver apps/work/ofl_historico.py): o oflMain.py
# verifica contra o volume mais novo as previsões guardadas que o alcançam
# (leads +1..+6), guarda a desta passada e apaga as vencidas.
#
# retorna o código de saída do oflMain.py: 0 = ao menos um backend
# concluiu; OFL_SAIDA_SEM_SERIE_VALIDA = série com buraco; outro = erro
#
# uso: executa_optical_flow <radar> <alcance> <prefixo> <última entrada>
#
executa_optical_flow()
{
    local ls_radar="$1" li_alcance="$2" ls_prefixo="$3" ls_entrada="$4"
    local ls_diretorio_temporario="${OFL_TEMP}/${ls_prefixo}"

    log "[info]: calculando optical flow para ${ls_prefixo}..."

    mkdir -p "${ls_diretorio_temporario}"
    muda_para_diretorio "${OFL_PATH}"

    local larr_opcao_verify=()
    if [ "${OFL_VERIFY}" = true ]; then
        larr_opcao_verify=(--verify --historico-previsoes "${OFL_STATE}/hist_${ls_prefixo}")
    fi

    local li_codigo_saida=0
    PYTHONPATH="${OFL_LIB_DIR}/apps${PYTHONPATH:+:${PYTHONPATH}}" timeout "${OFL_TIMEOUT_SECS}" \
        python3 "${OFL_LIB_DIR}/apps/oflMain.py" \
        -r "${ls_radar}" -a "${li_alcance}" --ultima-entrada "${ls_entrada}" \
        --limiar-dbz "${OFL_LIMIAR_CHUVA_DBZ}" \
        --limiar-movimento-dbz "${OFL_LIMIAR_MOVIMENTO_DBZ}" \
        --catalog "${OFL_CATALOG_DB}" --cappi-dir "${OFL_CAPPI_DIR}" \
        -p "${ls_prefixo}" -s "${ls_diretorio_temporario}" "${larr_opcao_verify[@]}" \
        >> "${OFL_LOG_APP}" 2>> "${OFL_LOG_ERR}" || li_codigo_saida=$?

    loga_falha_do_oflmain "${ls_prefixo}" "${li_codigo_saida}"
    acumula_verificacao "${ls_prefixo}" "${ls_diretorio_temporario}"

    return "${li_codigo_saida}"

} # executa_optical_flow

# < GIFs (oflMakGIF.py) >--------------------------------------------------------------
#
# cada backend tem dois GIFs em data/output/:
#   <R>_<A>_now_<backend>.gif   previsão atual
#   <R>_<A>_prv_<backend>.gif   previsão anterior
# um backend sem previsão recebe o GIF de aviso OFL_GIF_SEM_PREVISAO.

# -------------------------------------------------------------------------------------
# uso: caminho_gif <prefixo> <now|prv> <backend>
#
caminho_gif()
{
    echo "${OFL_OUT}/$1_$2_$3.gif"

} # caminho_gif

# -------------------------------------------------------------------------------------
# caminho do GIF de aviso "sem previsão": o de OFL_ASSETS (árvore de dados)
# se existir; senão a cópia versionada no repositório (data/assets/), para
# que uma árvore de dados nova (ex.: ~/Public/oflw) funcione sem instalação
# manual do asset
#
# uso: caminho_gif_sem_previsao
#
caminho_gif_sem_previsao()
{
    local ls_gif_dados="${OFL_ASSETS}/${OFL_GIF_SEM_PREVISAO}"

    if [ -f "${ls_gif_dados}" ]; then
        echo "${ls_gif_dados}"
        return 0
    fi

    echo "${OFL_LIB_DIR}/data/assets/${OFL_GIF_SEM_PREVISAO}"

} # caminho_gif_sem_previsao

# -------------------------------------------------------------------------------------
# copia o GIF de aviso "sem previsão" para o destino, de forma atômica: copia
# para um temporário oculto no mesmo diretório e renomeia (mv no mesmo
# sistema de arquivos é um rename), para o dashboard (19.dash) nunca ler um
# GIF pela metade -- o mesmo cuidado do grava_gif_atomico do oflMakGIF.py
#
# uso: copia_gif_sem_previsao <destino>
#
copia_gif_sem_previsao()
{
    local ls_temp
    ls_temp="$(dirname "$1")/.$(basename "$1").tmp"

    cp "$(caminho_gif_sem_previsao)" "${ls_temp}" && mv -f "${ls_temp}" "$1"

} # copia_gif_sem_previsao

# -------------------------------------------------------------------------------------
# para cada GIF do par (backends + montado), o "now" atual vira "prv". Sem "now", o "prv" recebe o
# aviso de "sem previsão".
#
# uso: rotaciona_gifs <prefixo>
#
rotaciona_gifs()
{
    local ls_prefixo="$1"
    local ls_gif ls_gif_atual ls_gif_anterior

    for ls_gif in "${OFL_GIFS_POR_PAR[@]}"; do
        ls_gif_atual=$(caminho_gif "${ls_prefixo}" now "${ls_gif}")
        ls_gif_anterior=$(caminho_gif "${ls_prefixo}" prv "${ls_gif}")

        # if/else explícito (e não "A && B || C"): se o mv falhasse, o
        # "|| C" sobrescreveria o anterior com o aviso de erro
        if [ -f "${ls_gif_atual}" ]; then
            mv -f "${ls_gif_atual}" "${ls_gif_anterior}"
        else
            copia_gif_sem_previsao "${ls_gif_anterior}"
        fi
    done

} # rotaciona_gifs

# -------------------------------------------------------------------------------------
# o oflMain.py falhou: todos os backends ficam com o aviso de "sem previsão"
#
# uso: marca_todos_os_backends_sem_previsao <prefixo>
#
marca_todos_os_backends_sem_previsao()
{
    local ls_prefixo="$1"
    local ls_gif

    for ls_gif in "${OFL_GIFS_POR_PAR[@]}"; do
        copia_gif_sem_previsao "$(caminho_gif "${ls_prefixo}" now "${ls_gif}")"
    done

    log "[error]: sem nowcast para ${ls_prefixo} (optical flow falhou); GIFs marcados com aviso de erro."

} # marca_todos_os_backends_sem_previsao

# -------------------------------------------------------------------------------------
# roda o oflMakGIF.py: um GIF <prefixo>_now_<backend>.gif por subdiretório
# de backend em data/temp/<prefixo>/. Idade mínima dos frames 0 (-a 0): o
# oflMain.py já terminou, nenhum PNG está em gravação -- com o padrão de 3 s,
# os frames recém-gravados eram descartados. Falha ou timeout são ignorados aqui --
# preenche_gifs_ausentes cuida do que faltar.
#
# uso: executa_oflmakgif <prefixo>
#
executa_oflmakgif()
{
    local ls_prefixo="$1"

    muda_para_diretorio "${OFL_PATH}"

    PYTHONPATH="${OFL_LIB_DIR}/apps${PYTHONPATH:+:${PYTHONPATH}}" timeout "${OFL_TIMEOUT_SECS}" \
        python3 "${OFL_LIB_DIR}/apps/oflMakGIF.py" \
        -i "${OFL_TEMP}/${ls_prefixo}" -s "${OFL_OUT}" -f "${ls_prefixo}_now.gif" -a 0 \
        >> "${OFL_LOG_APP}" 2>> "${OFL_LOG_ERR}" || true

} # executa_oflmakgif

# -------------------------------------------------------------------------------------
# GIF "now" (de backend ou o montado) não gerado nesta execução (aquele
# backend falhou, ou teve poucos frames) recebe o aviso de "sem previsão"
#
# uso: preenche_gifs_ausentes <prefixo>
#
preenche_gifs_ausentes()
{
    local ls_prefixo="$1"
    local ls_gif ls_gif_atual

    for ls_gif in "${OFL_GIFS_POR_PAR[@]}"; do
        ls_gif_atual=$(caminho_gif "${ls_prefixo}" now "${ls_gif}")

        if [ -f "${ls_gif_atual}" ]; then
            continue
        fi

        copia_gif_sem_previsao "${ls_gif_atual}"
        log "[warn]: GIF ${ls_gif} ausente -- usando aviso de erro."
    done

} # preenche_gifs_ausentes

# -------------------------------------------------------------------------------------
# uso: remove_diretorio_temporario <prefixo>
#
remove_diretorio_temporario()
{
    local ls_diretorio_temporario="${OFL_TEMP}/$1"

    if [ -d "${ls_diretorio_temporario}" ]; then
        rm -rf "${ls_diretorio_temporario}"
    fi

} # remove_diretorio_temporario

# -------------------------------------------------------------------------------------
# atualiza os GIFs do par: rotaciona now -> prv e gera os novos "now".
#
# com o oflMain.py tendo falhado (<falhou> = 1), todos os "now" recebem o
# aviso de "sem previsão" e o diretório temporário é mantido para inspeção.
#
# uso: gera_gifs <prefixo> <falhou: 0|1>
#
gera_gifs()
{
    local ls_prefixo="$1" li_falhou="${2:-0}"

    log "[info]: gerando GIF ${ls_prefixo}..."

    mkdir -p "${OFL_OUT}"
    rotaciona_gifs "${ls_prefixo}"

    if (( li_falhou )); then
        marca_todos_os_backends_sem_previsao "${ls_prefixo}"
        return 0
    fi

    executa_oflmakgif "${ls_prefixo}"
    preenche_gifs_ausentes "${ls_prefixo}"
    remove_diretorio_temporario "${ls_prefixo}"

    log "[info]: geração de GIF concluída."

} # gera_gifs

# < processamento de um par >----------------------------------------------------------

# -------------------------------------------------------------------------------------
# corpo de processa_par, já com o lock do par. Retorna 0 se deu certo ou
# não havia nada a fazer, 1 se o par falhou (ver códigos no topo do arquivo).
#
# uso: processa_par_com_lock <radar> <alcance> <prefixo>
#
processa_par_com_lock()
{
    local ls_radar="$1" li_alcance="$2" ls_prefixo="$3"

    local ls_entrada
    if ! ls_entrada=$(busca_ultima_entrada "${ls_radar}" "${li_alcance}"); then
        log "[error]: falha ao consultar a última entrada de ${ls_prefixo} (ver ${OFL_LOG_ERR})."
        return 1
    fi

    if [ -z "${ls_entrada}" ]; then
        log "[info]: nenhum CAPPI observado catalogado para ${ls_prefixo}."
        return 0
    fi

    if ! tem_entrada_nova "${ls_prefixo}" "${ls_entrada}"; then
        log "[info]: sem volume novo para ${ls_prefixo} (última entrada=${ls_entrada})."
        return 0
    fi

    if entrada_muito_antiga "${ls_entrada}"; then
        loga_entrada_muito_antiga "${ls_prefixo}" "${ls_entrada}"
        return 0
    fi

    local li_codigo_saida=0
    executa_optical_flow "${ls_radar}" "${li_alcance}" "${ls_prefixo}" "${ls_entrada}" || \
        li_codigo_saida=$?

    local li_falhou=1
    if (( 0 == li_codigo_saida )); then
        li_falhou=0
    fi

    gera_gifs "${ls_prefixo}" "${li_falhou}"

    # série inválida: o diretório temporário não tem nada a inspecionar
    if (( OFL_SAIDA_SEM_SERIE_VALIDA == li_codigo_saida )); then
        remove_diretorio_temporario "${ls_prefixo}"
    fi

    # o marcador avança se deu certo ou se a série é inválida (definitivo:
    # esse volume nunca terá série válida). Uma falha passageira (ex.: .npy
    # ainda sendo gravado) é tentada de novo na próxima passada
    if (( 0 == li_codigo_saida || OFL_SAIDA_SEM_SERIE_VALIDA == li_codigo_saida )); then
        grava_ultima_entrada "${ls_prefixo}" "${ls_entrada}"
    fi

    log "[info]: processamento de ${ls_prefixo} concluído."

    # falha (passageira ou não) do oflMain.py: o ofl_run.sh a conta
    if (( 0 != li_codigo_saida && OFL_SAIDA_SEM_SERIE_VALIDA != li_codigo_saida )); then
        return 1
    fi

    return 0

} # processa_par_com_lock

# -------------------------------------------------------------------------------------
# gera o nowcast e os GIFs de um par radar/alcance, se houver volume
# observado novo e recente. Um lock por par (descritor 300) garante que dois
# processos nunca trabalhem no mesmo par ao mesmo tempo (par ocupado = 0).
#
# retorna o código de processa_par_com_lock (1 = falha do par)
#
# uso: processa_par <radar> <alcance>
#
processa_par()
{
    local ls_radar="$1" li_alcance="$2"
    local ls_prefixo="${ls_radar}_${li_alcance}"

    log "[info]: processando ${ls_prefixo}..."

    # outro processo já está neste par: nada a fazer
    exec 300>"${OFL_STATE}/proc_${ls_prefixo}.lock"
    if ! flock -n 300; then
        exec 300>&-
        return 0
    fi

    local li_codigo=0
    processa_par_com_lock "${ls_radar}" "${li_alcance}" "${ls_prefixo}" || li_codigo=$?

    # libera o lock fechando o descritor
    exec 300>&-

    return "${li_codigo}"

} # processa_par

# < the end >--------------------------------------------------------------------------
