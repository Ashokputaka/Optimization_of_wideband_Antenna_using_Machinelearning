# Optimization of Wideband Antenna Using Machine Learning
**[Open the live dashboard](https://optimizationofwidebandantennausingmachinelearning.streamlit.app/)**

A Streamlit dashboard and a machine learning pipeline built on 419,920 HFSS simulation rows of a circular-patch wideband antenna. Enter a target frequency between 1 and 10 GHz and the tool finds the best simulated design for it, with its dimensions, S11, gain, directivity and operating bandwidth.

![Antenna geometry](antenna.png)

## The data

| | |
|---|---|
| Simulation rows | 419,920 |
| Antenna designs | 2,320 (each simulated at every frequency) |
| Frequencies | 181, from 1.00 to 10.00 GHz in 0.05 GHz steps |
| Rows with S11 below -10 dB | 56% |

Inputs are the 7 antenna dimensions (`r1`, `w3`, `h3`, `fl`, `fw`, `pw`, `pl`). Outputs are S11, gain and directivity.

## What the dashboard does

- **Design tool:** pick a frequency (or a common band such as GPS, Wi-Fi, 5G) and choose the design with the highest gain, the widest bandwidth, or the lowest S11. It shows dimensions, performance, the design's full S11, gain and directivity curves from 1 to 10 GHz, its real -10 dB operating band, the top 10 designs, typical uses of the band, and a CSV download.
- **Performance trends:** best achievable performance across the band, how many designs work at each frequency, and how each dimension changes with frequency.
- **Model and data:** dataset facts, the design space explored, the training steps and the model's test scores.

## A finding about the data

A low S11 alone does not make a good antenna. 29% of all simulated rows have negative gain, and 507 designs stay below -10 dB at every frequency. Many of these are matched but radiate poorly. For that reason the tool defaults to the highest-gain design and lets you set a minimum gain.

## Machine learning model

`train_model.py` keeps the rows with S11 below -10 dB, summarises each frequency (mean dimensions and best, average and worst S11, gain and directivity), and trains a multi-output Gradient Boosting regressor (500 trees, depth 6, learning rate 0.05) that predicts 16 outputs from frequency. The summaries are split 85% / 15% at random.

| Score on 28 held-out frequencies | R² |
|---|---|
| Overall | 0.923 |
| 7 dimensions | 0.972 to 0.999 |
| Gain and directivity | 0.999 or higher |
| Best S11 | 0.958 |
| Maximum S11 | -0.14 |

Maximum S11 scores below zero because the -10 dB filter keeps it almost constant, so there is little to predict. This lowers the overall score.

## Limitations

- The split is random across frequencies, so the scores measure interpolation between simulated frequencies, not accuracy on new antenna designs.
- All values come from simulation. No fabricated or measured results are included.
- The dashboard selects real simulated designs and displays the model's scores. It does not call the trained model.
- Averaged dimensions are not guaranteed to form a working antenna, so the tool shows a real design and uses averages only as context.
- Frequency is the only input, and the design space is limited to the values tried in the HFSS sweep.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain the model (writes to `models/`):

```bash
python train_model.py
```

## Project structure

```
app.py               Streamlit dashboard
train_model.py       Data preparation, training and evaluation
dataset.csv          HFSS simulation data
models/meta.json     Model test scores read by the dashboard
images/antenna.png   Antenna geometry diagram
.streamlit/          Light theme settings
```

## Tools

Python, pandas, NumPy, scikit-learn, Plotly, Streamlit, Ansys HFSS.
