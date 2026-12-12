# Export donor/cell-type pseudobulk from a trusted Seurat RDS.
# Usage: Rscript data/prepare_yamanaka_seurat.R inspect input.rds
# Rscript data/prepare_yamanaka_seurat.R export input.rds output.csv study donor age cell_type
suppressPackageStartupMessages(library(Seurat))
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE)
if (length(args)<2 || !args[1] %in% c("inspect","export")) stop("Use inspect or export")
obj <- readRDS(args[2])
if (!inherits(obj,"Seurat")) stop("Expected Seurat object")
md <- obj[[]]
if (args[1]=="inspect") {
  print(names(md)); print(Assays(obj)); print(dim(obj))
  quit(status=0)
}
if (length(args)!=7) stop("Need output, study, donor column, age column, cell type column")
out <- args[3]; study <- args[4]
if (file.exists(out)) stop("Refusing overwrite")
cols <- args[5:7]
if (!all(cols %in% names(md))) stop("Missing metadata columns")
if (!"RNA" %in% Assays(obj)) stop("RNA assay missing")
# Only raw counts; a multilayer object must be explicitly joined upstream.
counts <- GetAssayData(obj, assay="RNA", slot="counts")
if (!nrow(counts) || !ncol(counts)) stop("Raw count assay empty")
if (!all(colnames(counts) %in% rownames(md))) stop("Metadata mismatch")
md <- md[colnames(counts),,drop=FALSE]
raw <- if (inherits(counts,"sparseMatrix")) counts@x else as.vector(counts)
if (any(!is.finite(raw) | raw<0 | abs(raw-round(raw))>1e-5)) stop("Invalid counts")
genes <- rownames(counts)
if (anyDuplicated(genes) || any(!nzchar(genes))) stop("Invalid feature IDs")
donor <- trimws(as.character(md[[cols[1]]]))
age <- suppressWarnings(as.numeric(as.character(md[[cols[2]]])))
cell <- trimws(as.character(md[[cols[3]]]))
if (anyNA(donor) || anyNA(age) || anyNA(cell) || any(!nzchar(donor)|!nzchar(cell)|!is.finite(age))) stop("Invalid metadata")
if (any(vapply(split(age,donor),function(a) length(unique(a))!=1,logical(1)))) stop("Inconsistent donor age")
eligible <- which(age>=18 & age<=120)
groups <- split(eligible,interaction(donor[eligible],cell[eligible],drop=TRUE))
rows <- list()
for (idx in groups) {
  if (length(idx)<30) next
  totals <- Matrix::rowSums(counts[,idx,drop=FALSE])
  if (sum(totals)<=0) next
  rows[[length(rows)+1]] <- c(paste0(study,":",donor[idx[1]]),study,age[idx[1]],cell[idx[1]],log1p(totals*1e6/sum(totals)))
}
if (!length(rows)) stop("No eligible pseudobulks")
result <- as.data.frame(do.call(rbind,rows),stringsAsFactors=FALSE)
names(result) <- c("donor_id","study_id","age","cell_type",paste0("gene:",genes))
write.csv(result,out,row.names=FALSE)
cat("Wrote",nrow(result),"donor-cell type rows\n")
