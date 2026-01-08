## Lightweight ML for Wavefront Control in Coronagraphs

This repo contains the excerpt of code relevant to my Independent Work submission.

### Setup

In your preferred environment, install the given python packages.

`pip install -r requirements.txt`

To test proper installation, run

`python data_generator.py`

This should generate a default dataset in the `/data` directory.

Note, that the models and their evaluation data is included within this repository. Therefore, it is only necessary to run visualizations in order recreate paper results. However, the options for generating data, training models, and evaluating models are also included here.

### Data Generation

See `data_generator.py` for argument options. For example, here is I generated my datasets:

`python data_generator.py --N 100000 --output data/dataset100K25M_orth.pkl --num-modes=25 --basis-type orthogonal --dm-random-noise 1e-7 --num-airy 5 --pixels-per-spacial-res 2`

`python data_generator.py --N 100000 --output data/dataset100K25M_orth_rand.pkl --num-modes=25 --basis-type orthogonal --dm-random-noise 1e-7 --dm-random-noise-std 1e-8 --num-airy 5 --pixels-per-spacial-res 2`

`python data_generator.py --N 100000 --output data/dataset100K25M_LA.pkl --num-modes=25 --basis-type orthogonal --dm-random-noise 1e-6 --num-airy 7 --pixels-per-spacial-res 2`

### Training

See `train_job.py` for argument options. Here is how I trained one of my models:

`python train_job.py --datapath data/dataset100K25M_LA.pkl --model_type fc1 --norm zscore --epochs 200 --batch_size 256 --lr 1e-3 --val_split 0.2 --seed 42 --train_type images --out_dir [MY OUTPUT DIR] --weight_decay 0.0 --mag_cost 1.0 --fc1_hidden 64 --fc1_activation leaky_relu --fc1_dropout 0.2 --fc1_encoder_enabled --fc1_filter_sizes 3 3 3 --fc1_filter_channels 8 16 32 --fc1_final_embedding_size 20 --fc1_final_embedding_channels 32 --fc1_final_activation none --cpu_only`

### Evaluations

To evaluate my pre-trained models, run the `mass_eval.ipynb` notebook. This may take time on the order of hours.

Mass eval also contains residual surface generation, which takes a very long time.

### Visualizations

To visualize results, run the `visualize_mass_results.ipynb` notebook. It contains the evaluative figures present within the paper.

To generate the explanatory figures, run the `coronagraph_properties.ipynb` notebook.
