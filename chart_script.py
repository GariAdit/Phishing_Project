import plotly.express as px
import pandas as pd
import plotly.graph_objects as go

# Class distribution data
class_data = {"Good": 27473, "Bad": 27473}

# Create DataFrame
df = pd.DataFrame(list(class_data.items()), columns=['Class', 'Count'])

# Create pie chart
fig = go.Figure(data=[go.Pie(
    labels=df['Class'],
    values=df['Count'],
    marker_colors=['#1FB8CD', '#DB4545']
)])

fig.update_layout(
    title='URL Class Distribution',
    uniformtext_minsize=14, 
    uniformtext_mode='hide'
)

# Save the chart
fig.write_image('class_distribution_chart.png')