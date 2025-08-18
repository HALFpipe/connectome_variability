import pickle, numpy as np, xarray as xr
from itertools import chain
import plotly.express as px
from dash import Dash, dcc, html
from dash.dependencies import Input, Output
from create_xarray import create_xarray

# conda activate jupyter_stats

def make_std_array(ds, pipeline_index, subject_index):
    # get all cells × iterations for this pipeline+subject
    data = ds.functional_connectivity.sel(
        pipeline=ds.pipeline[pipeline_index],
        subject=ds.subject[subject_index]
    ).values  # shape (n_cells, n_iterations)
    stds = np.nanstd(data, axis=1, ddof=1)
    k = int((1 + np.sqrt(1 + 8*stds.shape[0]))/2)
    mat = np.full((k, k), np.nan)
    tril = np.tril_indices(k, -1)
    mat[tril] = stds
    return mat

data_fm24 = pickle.load(open('data/fm25_feature-matrices.pkl','rb'))
ds_fm24   = create_xarray(data_fm24, "fm25")

# precompute the tril mapping once
k = int((1 + np.sqrt(1 + 8*ds_fm24.sizes['cell']))/2)
tril_idx = np.tril_indices(k, -1)
cell_map = { (i,j): n for n,(i,j) in enumerate(zip(*tril_idx)) }

app = Dash(__name__)

app.layout = html.Div([
    html.Div([
        html.Label("Pipeline"),
        dcc.Dropdown(
            id='pipeline-dropdown',
            options=[
                {'label': p, 'value': i}
                for i, p in enumerate(ds_fm24.pipeline.values)
            ],
            value=0
        ),
        html.Label("Subject"),
        dcc.Dropdown(
            id='subject-dropdown',
            options=[
                {'label': s, 'value': i}
                for i, s in enumerate(ds_fm24.subject.values)
            ],
            value=0
        ),
    ], style={'width':'20%', 'display':'inline-block', 'verticalAlign':'top'}),

    html.Div(style={'display':'flex'}, children=[
        html.Div(dcc.Graph(id='heatmap'),   style={'flex':1, 'padding':'10px'}),
        html.Div(dcc.Graph(id='histogram'), style={'flex':1, 'padding':'10px'}),
    ]),
    html.Div(id='click-output', style={'padding':'10px'}),
    
])


# 1) regenerate the std‐heatmap whenever pipeline or subject changes
@app.callback(
    Output('heatmap', 'figure'),
    Input('pipeline-dropdown', 'value'),
    Input('subject-dropdown',  'value'),
)
def update_heatmap(pipe_idx, subj_idx):
    std_mat = make_std_array(ds_fm24, pipe_idx, subj_idx)
    fig = px.imshow(
        std_mat,
        color_continuous_scale='viridis',
        origin='lower',
        labels={'x':'ROI','y':'ROI'},
        zmin=0,
        zmax=0.15, #blocked maximum acrross all pipelines and subjects
        title=f"Std dev for pipeline {ds_fm24.pipeline.values[pipe_idx]}, subject {ds_fm24.subject.values[subj_idx]}"
    )
    fig.update_layout(margin=dict(l=20,r=20,t=40,b=20))
    return fig

# 2) when you click the heatmap, build the histogram for that cell+selection
@app.callback(
    Output('histogram',    'figure'),
    Output('click-output', 'children'),
    Input('heatmap',       'clickData'),
    Input('pipeline-dropdown', 'value'),
    Input('subject-dropdown',  'value'),
)
def update_histogram(clickData, pipe_idx, subj_idx):
    if not clickData:
        return {}, "Click on a lower‐triangle cell to see its FC distribution."

    pt = clickData['points'][0]
    row, col = int(pt['y']), int(pt['x'])
    if (row, col) not in cell_map:
        return {}, "Clicked outside valid cell."

    cell_idx = cell_map[(row, col)]
    series = ds_fm24.functional_connectivity.isel(
        cell=cell_idx,
        pipeline=pipe_idx,
        subject= subj_idx
    ).values

    fig = px.histogram(
        series,
        nbins=25,
        title=f"FC across iterations (cell #{cell_idx})",
    )
    info = f"Pipeline={ds_fm24.pipeline.values[pipe_idx]}, subject={ds_fm24.subject.values[subj_idx]}, cell={cell_idx} (row {row}, col {col})"
    return fig, info

if __name__ == '__main__':
    app.run(debug=True)
