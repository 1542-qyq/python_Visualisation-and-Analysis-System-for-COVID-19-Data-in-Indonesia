import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from dash import Dash, dcc, html, Input, Output
import dash_bootstrap_components as dbc

# 读取数据
df = pd.read_csv('data_fixed_clean.csv', parse_dates=['tanggal'])

# 1. 创建Dash实例
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])# 加载Bootstrap样式

# 2. 定义布局
app.layout = dbc.Container([ # 前端布局
    dbc.Row([
        dbc.Col(html.H1("印尼COVID-19疫情交互式分析仪表板", 
                       className="text-center mb-4"), width=12)
    ]), # 最外层容器
    
    dbc.Row([
        dbc.Col([
            html.Label("选择分析指标:"),
            dcc.Dropdown( # 下拉框，id用于回调函数
                id='metric-selector',
                options=[
                    {'label': '累计确诊', 'value': 'konfirmasi'},
                    {'label': '累计治愈', 'value': 'sembuh'},
                    {'label': '累计死亡', 'value': 'meninggal'},
                    {'label': '死亡率', 'value': '死亡率'},
                    {'label': '治愈率', 'value': '治愈率'}
                ],
                value='konfirmasi',# 默认选中累计确诊
                clearable=False # 不允许用户清空
            )
        ], width=6),
        
        dbc.Col([
            html.Label("选择时间范围:"),
            dcc.DatePickerRange(
                id='date-range',
                min_date_allowed=df['tanggal'].min(),
                max_date_allowed=df['tanggal'].max(),
                start_date=df['tanggal'].min(),
                end_date=df['tanggal'].max()
            )
        ], width=6)
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col(dcc.Graph(id='main-chart'), width=12)
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col(dcc.Graph(id='daily-new-chart'), width=6),
        dbc.Col(dcc.Graph(id='rate-chart'), width=6)
    ], className="mb-4"),
    
     dbc.Row([
        dbc.Col(dcc.Graph(id='heatmap-chart'), width=12)
    ], className="mb-4"),
    
    # 面积堆叠图
    dbc.Row([
        dbc.Col(dcc.Graph(id='area-chart'), width=12)
    ])
], fluid=True)


# 3. 定义回调函数
@app.callback( # 回调声明（自动触发）
    [Output('main-chart', 'figure'), # 更新id为main-chart的图表，更新的是figure（图像内容）
     Output('daily-new-chart', 'figure'),
     Output('rate-chart', 'figure'),
     Output('heatmap-chart', 'figure'),
     Output('area-chart', 'figure')], 
    [Input('metric-selector', 'value'), # 触发条件：下拉框变了/日期变了
     Input('date-range', 'start_date'),
     Input('date-range', 'end_date')]
)
def update_charts(selected_metric, start_date, end_date): # 回调函数本体，selected_metric用户选的指标，start_date/end_date时间
    try:
        # 筛选数据（重要）
        mask = (df['tanggal'] >= start_date) & (df['tanggal'] <= end_date)
        filtered_df = df.loc[mask] # 得到筛选后的数据表
        
        if len(filtered_df) == 0:
            # 返回空图表
            empty_fig = go.Figure()
            empty_fig.add_annotation(
                text="该时间段无数据",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return [empty_fig] * 5
        
        # 图表1：主指标趋势图 （折线图）
        fig1 = go.Figure() # 创建一个空图表
        fig1.add_trace(go.Scatter(
            x=filtered_df['tanggal'], #日期
            y=filtered_df[selected_metric],# 用户选的指标（确诊/治愈/死亡）
            mode='lines+markers', # 折线+点
            name=selected_metric,
            line=dict(width=3)
        ))
        fig1.update_layout(
            title=f'{selected_metric}趋势',
            xaxis_title='日期',
            yaxis_title='数值',
            hovermode='x unified'
        )
        
        # 图表2：每日新增 （柱状图）
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=filtered_df['tanggal'],
            y=filtered_df['新增确诊'],
            name='新增确诊',
            marker_color='crimson'
        ))
        
        # 添加7日移动平均（如果数据足够）
        if len(filtered_df) >= 7:
            fig2.add_trace(go.Scatter(
                x=filtered_df['tanggal'],
                y=filtered_df['新增确诊'].rolling(7).mean(),
                mode='lines',
                name='7日移动平均',
                line=dict(color='black', width=2)
            ))
        
        fig2.update_layout(
            title='每日新增确诊病例',
            xaxis_title='日期',
            yaxis_title='新增确诊数'
        )
        
        # 图表3：死亡率与治愈率
        fig3 = make_subplots(specs=[[{"secondary_y": True}]])
        fig3.add_trace(
            go.Scatter(x=filtered_df['tanggal'], y=filtered_df['死亡率'],
                      name='死亡率', line=dict(color='red')),
            secondary_y=False
        )
        fig3.add_trace(
            go.Scatter(x=filtered_df['tanggal'], y=filtered_df['治愈率'],
                      name='治愈率', line=dict(color='green')),
            secondary_y=True
        )
        fig3.update_layout(
            title='死亡率 vs 治愈率',
            xaxis_title='日期'
        )
        fig3.update_yaxes(title_text="死亡率 (%)", secondary_y=False)
        fig3.update_yaxes(title_text="治愈率 (%)", secondary_y=True)
        
        # 图表4：热力图（每周新增模式）
        # 确保有足够的数据生成热力图
        if len(filtered_df) >= 7:
            filtered_df['weekday'] = filtered_df['tanggal'].dt.dayofweek
            filtered_df['week'] = filtered_df['tanggal'].dt.isocalendar().week
            
            pivot_data = filtered_df.pivot_table(
                values='新增确诊',
                index='weekday',
                columns='week',
                aggfunc='sum',
                fill_value=0
            )
            
            # 确保pivot_data不为空
            if not pivot_data.empty and pivot_data.shape[0] > 0 and pivot_data.shape[1] > 0:
                fig4 = go.Figure(data=go.Heatmap(
                    z=pivot_data.values,
                    x=pivot_data.columns.astype(str),
                    y=['周一', '周二', '周三', '周四', '周五', '周六', '周日'],
                    colorscale='Reds',
                    hoverongaps=False
                ))
                fig4.update_layout(
                    title='每周新增确诊热力图',
                    xaxis_title='周数',
                    yaxis_title='星期'
                )
            else:
                fig4 = go.Figure()
                fig4.add_annotation(
                    text="数据不足以生成热力图",
                    xref="paper", yref="paper",
                    x=0.5, y=0.5, showarrow=False
                )
        else:
            fig4 = go.Figure()
            fig4.add_annotation(
                text="需要至少7天数据生成热力图",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
        
        # 图表5：面积堆叠图
        # 计算当前确诊数
        filtered_df['当前确诊'] = filtered_df['konfirmasi'] - filtered_df['sembuh'] - filtered_df['meninggal'] # 计算正在治疗中的人数，是派生指标
        filtered_df['当前确诊'] = filtered_df['当前确诊'].clip(lower=0)
        
        # 创建面积堆叠图
        fig5 = go.Figure()
        
        # 添加治疗中区域（最底层）
        fig5.add_trace(go.Scatter(
            x=filtered_df['tanggal'],
            y=filtered_df['当前确诊'],
            mode='lines',
            name='治疗中',
            stackgroup='one', # stackgroup表示堆叠，多条线爹在一起行程面积图
            line=dict(width=0.5, color='rgb(255, 167, 38)'),
            fillcolor='rgba(255, 167, 38, 0.6)'
        ))
        
        # 添加已治愈区域
        fig5.add_trace(go.Scatter(
            x=filtered_df['tanggal'],
            y=filtered_df['sembuh'],
            mode='lines',
            name='已治愈',
            stackgroup='one',
            line=dict(width=0.5, color='rgb(76, 175, 80)'),
            fillcolor='rgba(76, 175, 80, 0.6)'
        ))
        
        # 添加已死亡区域
        fig5.add_trace(go.Scatter(
            x=filtered_df['tanggal'],
            y=filtered_df['meninggal'],
            mode='lines',
            name='已死亡',
            stackgroup='one',
            line=dict(width=0.5, color='rgb(244, 67, 54)'),
            fillcolor='rgba(244, 67, 54, 0.6)'
        ))
        
        fig5.update_layout(
            title='病例状态演变分析 (面积堆叠图)',
            xaxis_title='日期',
            yaxis_title='病例数',
            hovermode='x unified',
            showlegend=True
        )
        
        return fig1, fig2, fig3, fig4, fig5 # 一次回调，同时更新5张图
        
    except Exception as e:
        # 错误处理
        print(f"图表生成错误: {e}")
        error_fig = go.Figure()
        error_fig.add_annotation(
            text=f"图表生成错误: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
        return [error_fig] * 5

if __name__ == '__main__':
    app.run(debug=True, port=8050)