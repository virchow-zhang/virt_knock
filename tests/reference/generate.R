# Run from the repository root. Supply a directory containing the unmodified
# pcNet.R and manifoldAlignment.R from scTenifoldNet 1.4.3, and dRegulation.R
# from scTenifoldKnk 2.0.0 saved as scTenifoldKnk-dRegulation.R.
library(Matrix)
args <- commandArgs(trailingOnly=TRUE)
if (length(args)) {
  for (f in c("pcNet.R", "manifoldAlignment.R", "scTenifoldKnk-dRegulation.R"))
    source(file.path(args[1], f))
} else {
  pcNet <- getFromNamespace("pcNet", "scTenifoldNet")
  manifoldAlignment <- getFromNamespace("manifoldAlignment", "scTenifoldNet")
  dRegulation <- getFromNamespace("dRegulation", "scTenifoldKnk")
}
set.seed(21)
genes <- sprintf("G%02d", 1:12)
counts <- matrix(rpois(12*32, 100), nrow=12, dimnames=list(genes, paste0("C", 1:32)))
pc <- as.matrix(pcNet(counts, nComp=3, q=0, nCores=1))
wt <- t(pc)
ko <- wt
ko["G01", ] <- 0
ma <- manifoldAlignment(wt, ko, d=2, nCores=1)
dr <- dRegulation(ma, gKO="G01")
write.csv(counts, "tests/reference/counts.csv")
write.csv(pc, "tests/reference/pc.csv")
write.csv(dr, "tests/reference/dr.csv", row.names=FALSE)

# Non-symmetric sparse network with separated leading modes, above the
# Python dense solver threshold. Store nonzero edges and the R results.
n <- 300
genes <- sprintf("G%03d", seq_len(n))
wt <- matrix(0, n, n, dimnames=list(genes, genes))
set.seed(42)
for (i in seq_len(n)) {
  j <- sample(setdiff(seq_len(n), i), 6)
  wt[i, j] <- runif(6, -.2, .2)
}
wt[3:28, 1] <- -.75
wt[3:19, 2] <- -.6
ko <- wt
ko["G003", ] <- 0
ma <- manifoldAlignment(wt, ko, d=2, nCores=1)
dr <- dRegulation(ma, gKO="G003")
idx <- which(wt != 0, arr.ind=TRUE)
write.csv(data.frame(i=idx[,1], j=idx[,2], value=wt[idx]),
          "tests/reference/edges.csv", row.names=FALSE)
write.csv(dr, "tests/reference/dr_sparse.csv", row.names=FALSE)
