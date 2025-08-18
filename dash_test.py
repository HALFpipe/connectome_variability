# created by matteo mancini :)

import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.express as px
import numpy as np



# Create a sample image
img_array = np.random.rand(100, 100) * 255
fig = px.imshow(img_array, color_continuous_scale='gray')

app = dash.Dash(__name__)

app.layout = html.Div([html.Div(style={'display': 'flex'}, children=[
    html.Div(dcc.Graph(id='image-graph', figure=fig),
             style={'flex': 1, 'padding': '10px'}),
    html.Div(dcc.Graph(id='histogram-plot'),
              style={'flex': 1, 'padding': '10px'})]),
    html.Div(id='click-output', style={'flex': 2, 'padding': '10px'}),
])

@app.callback(
    Output('click-output', 'children'),
    Output('histogram-plot', 'figure'),
    Input('image-graph', 'clickData')
)
def display_click_data(clickData):
    if clickData:
        point_data = clickData['points'][0]
        x_coord = point_data['x']
        y_coord = point_data['y']

        selected_pixels = np.random.rand(100, 1) * 255
        # Create histogram
        fig_hist = px.histogram(selected_pixels, nbins=20, title="Histogram of Selected Region")
        return [f"Clicked at X: {x_coord}, Y: {y_coord}", fig_hist]
    return ["Click on the image to see coordinates.", {}]

if __name__ == '__main__':
    app.run(debug=True)

