import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt

def calculate_advanced_metrics(df):
    """计算高级统计指标"""
    print("\n📈 高级统计分析")
    print("="*50)
    
    # 1. 基本描述统计
    print("基本描述统计:")
    print(f"  数据天数: {len(df)}")
    print(f"  总确诊数: {df['konfirmasi'].iloc[-1]:,}")
    print(f"  总检测数: {df['jumlah_periksa'].iloc[-1]:,}")
    print(f"  检测确诊率: {(df['konfirmasi'].iloc[-1] / df['jumlah_periksa'].iloc[-1] * 100):.2f}%")
    
    # 2. 增长率计算
    df['确诊增长率'] = df['konfirmasi'].pct_change() * 100 # pct_change():和前一天比，变化了多少比例
    growth_stats = {
        '平均日增长率': df['确诊增长率'].mean(),
        '增长率标准差': df['确诊增长率'].std(),
        '最大单日增长': df['确诊增长率'].max(),
        '最大单日下降': df['确诊增长率'].min(),
    }
    
    print("\n增长率分析:")
    for key, value in growth_stats.items():
        print(f"  {key}: {value:.2f}%")
    
    # 3. 波动率计算（金融指标应用）
    returns = df['新增确诊'].pct_change().dropna()
    annual_volatility = returns.std() * np.sqrt(252)
    
    print(f"\n📊 波动率指标（金融分析方法）:")
    print(f"  日波动率: {returns.std():.4f}")
    print(f"  年化波动率: {annual_volatility:.2%}")
    
    # 4. 最大回撤
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()
    max_drawdown_date = df.loc[drawdown.idxmin(), 'tanggal'] if not drawdown.empty else None
    
    print(f"  最大回撤: {max_drawdown:.2%}")
    if max_drawdown_date:
        print(f"  最大回撤日期: {max_drawdown_date}")
    
    # 5. 夏普比率
    sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
    print(f"  夏普比率: {sharpe_ratio:.3f}")
    
    # 6. 相关性分析
    correlation_matrix = df[['新增确诊', '新增死亡', '新增治愈', '死亡率', '治愈率']].corr() # 得到一个数（-1到1），越接近1：正相关；越接近-1：负相关；接近0：没关系
    
    print("\n🔗 相关性分析:")
    print("  新增确诊与新增死亡: {:.3f}".format(correlation_matrix.loc['新增确诊', '新增死亡']))
    print("  新增确诊与新增治愈: {:.3f}".format(correlation_matrix.loc['新增确诊', '新增治愈']))
    print("  死亡率与治愈率: {:.3f}".format(correlation_matrix.loc['死亡率', '治愈率']))
    
    return {
        'growth_stats': growth_stats,
        'volatility': annual_volatility,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe_ratio,
        'correlation_matrix': correlation_matrix
    }

def predict_trend(df, days_ahead=7):
    """预测未来趋势"""
    print("\n🔮 趋势预测分析")
    print("="*40)
    
    # 准备数据
    X = np.arange(len(df)).reshape(-1, 1) #用第几天当自变量
    y = df['konfirmasi'].values # 用累计确诊当因变量
    
    # 线性回归
    lr = LinearRegression() #学习
    lr.fit(X, y)
    y_pred_lr = lr.predict(X)
    
    # 多项式回归（3次）
    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(X)
    lr_poly = LinearRegression()
    lr_poly.fit(X_poly, y)
    y_pred_poly = lr_poly.predict(X_poly)
    
    # 预测未来
    X_future = np.arange(len(df), len(df) + days_ahead).reshape(-1, 1)
    X_future_poly = poly.transform(X_future)
    
    future_pred_lr = lr.predict(X_future)
    future_pred_poly = lr_poly.predict(X_future_poly)
    
    print(f"未来{days_ahead}天预测结果:")
    print("线性回归预测:")
    for i, pred in enumerate(future_pred_lr, 1):
        print(f"  第{i}天: {pred:,.0f} 例")
    
    print("\n多项式回归预测:")
    for i, pred in enumerate(future_pred_poly, 1):
        print(f"  第{i}天: {pred:,.0f} 例")
    
    # 计算模型评估指标
    from sklearn.metrics import mean_absolute_error, r2_score
    mae_lr = mean_absolute_error(y, y_pred_lr)
    mae_poly = mean_absolute_error(y, y_pred_poly)
    r2_lr = r2_score(y, y_pred_lr)
    r2_poly = r2_score(y, y_pred_poly)
    
    print(f"\n模型评估:")
    print(f"  线性回归 - MAE: {mae_lr:,.0f}, R²: {r2_lr:.3f}")
    print(f"  多项式回归 - MAE: {mae_poly:,.0f}, R²: {r2_poly:.3f}")
    
    return {
        'linear_predictions': future_pred_lr,
        'poly_predictions': future_pred_poly,
        'metrics': {
            'linear_mae': mae_lr,
            'linear_r2': r2_lr,
            'poly_mae': mae_poly,
            'poly_r2': r2_poly
        }
    }

def generate_report(df):
    """生成分析报告"""
    print("\n📄 生成分析报告中...")
    
    # 计算所有指标
    advanced_metrics = calculate_advanced_metrics(df)
    predictions = predict_trend(df, days_ahead=7)
    
    # 创建报告文本
    report = f"""
    ========================================
    COVID-19 疫情分析报告
    数据时间: {df['tanggal'].min().date()} 至 {df['tanggal'].max().date()}
    生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
    ========================================
    
    一、基本统计
    ----------------------------------------
    总确诊数: {df['konfirmasi'].iloc[-1]:,}
    总治愈数: {df['sembuh'].iloc[-1]:,}
    总死亡数: {df['meninggal'].iloc[-1]:,}
    最终死亡率: {df['死亡率'].iloc[-1]:.2f}%
    最终治愈率: {df['治愈率'].iloc[-1]:.2f}%
    
    二、增长分析
    ----------------------------------------
    平均日增长率: {advanced_metrics['growth_stats']['平均日增长率']:.2f}%
    增长率波动: {advanced_metrics['growth_stats']['增长率标准差']:.2f}%
    
    三、风险指标（金融分析方法）
    ----------------------------------------
    年化波动率: {advanced_metrics['volatility']:.2%}
    最大回撤: {advanced_metrics['max_drawdown']:.2%}
    夏普比率: {advanced_metrics['sharpe_ratio']:.3f}
    
    四、趋势预测（未来7天）
    ----------------------------------------
    线性回归预测:
    """
    
    for i, pred in enumerate(predictions['linear_predictions'], 1):
        report += f"    第{i}天: {pred:,.0f} 例\n"
    
    report += f"""
    多项式回归预测:
    """
    
    for i, pred in enumerate(predictions['poly_predictions'], 1):
        report += f"    第{i}天: {pred:,.0f} 例\n"
    
    report += f"""
    五、模型评估
    ----------------------------------------
    线性回归 R²: {predictions['metrics']['linear_r2']:.3f}
    多项式回归 R²: {predictions['metrics']['poly_r2']:.3f}
    
    ========================================
    分析结论:
    1. 疫情发展呈现{'加速' if advanced_metrics['growth_stats']['平均日增长率'] > 0 else '放缓'}趋势
    2. 波动率指标显示疫情{'波动较大' if advanced_metrics['volatility'] > 0.1 else '相对平稳'}
    3. 预测模型对未来趋势提供参考，建议持续监测
    ========================================
    """
    
    # 保存报告
    report_file = 'covid_analysis_report.txt'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✅ 报告已生成: {report_file}")
    print("="*50)
    print(report)
    
    return report_file