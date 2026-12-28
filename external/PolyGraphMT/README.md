# PolyGraphMT

PolyGraphMT is a graph neural network for polymer property prediction. This folder holds the part that the PolyCoSci server uses:

- `src/polygraphmt`: the model and prediction code
- `models`: the checkpoints for thermal conductivity (`thermal`) and glass transition temperature (`tg`)
- `data/raw/TC_MD.csv`: the MD thermal conductivities used for training. The server leaves these polymers out of the search library.

The full package, with all models, training data, and training scripts, is at <https://github.com/sobinalosious/PolyGraphMT>.
