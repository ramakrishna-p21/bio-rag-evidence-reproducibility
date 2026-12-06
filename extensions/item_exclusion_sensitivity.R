# Post hoc item-exclusion sensitivity of the confirmatory co-primary outcomes (repeat 1).
# Reuses the frozen analysis functions unchanged. The full-population table must reproduce the published
# bytes before the exclusion table is written. Not a replacement for the confirmatory result.
#
#   OPENBLAS_CORETYPE=HASWELL OPENBLAS_NUM_THREADS=1 R_LIBS=<renv library> Rscript --vanilla \
#     extensions/item_exclusion_sensitivity.R ANALYSIS_DIR HANDOFF CSV PUBLISHED_RUN_DIR ITEM_ID OUT_DIR

a <- commandArgs(TRUE)
stopifnot(length(a) == 6, Sys.getenv("OPENBLAS_CORETYPE") == "HASWELL", Sys.getenv("OPENBLAS_NUM_THREADS") == "1")
names(a) <- c("analysis", "handoff", "csv", "published", "item", "out")
for (f in c("read_inputs.R", "accounting.R", "estimates.R", "bootstrap.R", "inference.R", "results.R")) {
  source(file.path(a[["analysis"]], "R", f))
}
record <- jsonlite::fromJSON(file.path(a[["published"]], "run_record.json"), simplifyVector = FALSE)
for (f in c("read_inputs.R", "accounting.R", "estimates.R", "bootstrap.R", "inference.R", "results.R")) {
  stopifnot(sha256_file(file.path(a[["analysis"]], "R", f)) == record$code$script_sha256[[paste0("R/", f)]])
}
stopifnot(sha256_file(a[["handoff"]]) == record$inputs$handoff_sha256,
          sha256_file(a[["csv"]]) == record$inputs$csv_sha256)
handoff <- jsonlite::fromJSON(a[["handoff"]], simplifyVector = FALSE)
rows <- read_table(a[["csv"]], handoff)
if (!is.data.frame(rows)) rows <- rows$rows
seed <- as.integer(record$seed$value)

accounting <- derive_accounting(rows, handoff)
table_of <- function(acc) coprimary_table(acc, coprimary_inference(acc, handoff, seed), handoff)

full <- table_of(accounting)
published <- file.path(a[["published"]], "coprimary_results.csv")
stopifnot(identical(csv_bytes(full, COPRIMARY_SCHEMA), readBin(published, "raw", file.size(published))))

membership <- do.call(rbind, lapply(names(accounting), function(o) {
  items <- accounting[[o]]$items
  hit <- items[items$item_id == a[["item"]], ]
  stopifnot(nrow(hit) == 1)
  data.frame(outcome = o, item_id = hit$item_id, paper_id = hit$paper_id, jats_state = hit$jats_state,
             pdf_state = hit$pdf_state, in_complete_cases = hit$complete,
             other_items_in_same_publication = sum(items$paper_id == hit$paper_id) - 1L)
}))
reduced <- lapply(accounting, function(x) {
  x$items <- x$items[x$items$item_id != a[["item"]], ]
  x
})
excluded <- table_of(reduced)

dir.create(a[["out"]], recursive = TRUE, showWarnings = FALSE)
target <- file.path(a[["out"]], c("confirmatory_full_reproduced.csv", "confirmatory_item_excluded.csv",
                                  "confirmatory_item_membership.csv"))
stopifnot(!any(file.exists(target)))
writeBin(csv_bytes(full, COPRIMARY_SCHEMA), target[1])
writeBin(csv_bytes(excluded, COPRIMARY_SCHEMA), target[2])
write.csv(membership, target[3], row.names = FALSE)
writeLines(c(R.version.string, paste("clubSandwich", utils::packageVersion("clubSandwich")), paste("seed", seed)),
           file.path(a[["out"]], "confirmatory_environment.txt"))
cat("full table reproduces the published bytes; excluded table written\n")
