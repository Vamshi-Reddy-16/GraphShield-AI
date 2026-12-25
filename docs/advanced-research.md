# Advanced research evidence

The AMLSim advanced suite executes APPNP, residual GCN, Jumping Knowledge,
TransformerConv, edge-aware NNConv, and PNA with a 10-epoch bounded budget.
The best observed test PR-AUC in the current run is PNA `0.374`, followed by
TransformerConv `0.354`. Residual GCN (`0.135`) and edge-aware NNConv (`0.151`)
are preserved as negative findings.

Self-supervised embeddings use only graph edges through the training cutoff.
DeepWalk and a biased Node2Vec-style skip-gram implementation underperformed
supervised models. GAE reached PR-AUC `0.211`; VGAE reached `0.170`. These are
research measurements on synthetic AMLSim data and are not operational fraud
claims.

