# The start.sh banner: INKLING in block letters, the TP layout, MIA AI LAB under it. Sourced by start.sh (sets M, D, R).
banner() {
  local m=${M:-} d=${D:-} r=${R:-}
  printf '%s' "$m"
  cat <<'ART'
  ██╗███╗   ██╗██╗  ██╗██╗     ██╗███╗   ██╗ ██████╗
  ██║████╗  ██║██║ ██╔╝██║     ██║████╗  ██║██╔════╝
  ██║██╔██╗ ██║█████╔╝ ██║     ██║██╔██╗ ██║██║  ███╗
  ██║██║╚██╗██║██╔═██╗ ██║     ██║██║╚██╗██║██║   ██║
  ██║██║ ╚████║██║  ██╗███████╗██║██║ ╚████║╚██████╔╝
  ╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝╚══════╝╚═╝╚═╝  ╚═══╝ ╚═════╝
ART
  local tp=${TP:-2} nodes variant="2 Small"
  if [[ "${DERISKED:-0}" == 1 || "${MODEL_LABEL:-}" == *[Dd]erisked* ]]; then variant="2 Small Derisked"; fi
  if [[ "$tp" == 4 ]]; then nodes="spark1..spark4"; else nodes="$(hostname), $(active_workers ', ')"; fi
  printf '%s  %s %s · TensorFold · TP=%s (%s× GB10: %s) + NFS%s\n' "$d" "$variant" "${QUANT_KIND:-NVFP4}" "$tp" "$tp" "$nodes" "$r"
  printf '%s  M I A   A I   L A B%s\n' "$m" "$r"
}
