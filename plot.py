import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import sys

# 设置中文字体
# 指定使用的中文字体列表，按优先级排列
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False


def load_data():
    """加载数据"""
    # 读取CSV文件，自动解析日期列
    df = pd.read_csv('data_fixed_clean.csv', parse_dates=['tanggal'])
    print("✅ 数据加载完成！")
    print(f"数据形状: {df.shape}")
    print(f"时间范围: {df['tanggal'].min()} 到 {df['tanggal'].max()}")
    return df


def generate_all_charts(df):
    """生成所有静态图表"""
    print("\n" + "=" * 50)
    print("开始生成静态图表...")
    print("=" * 50)

    # ========== 1. 折线图：时间序列趋势 ==========
    print("\n📈 绘制折线图...")
    plt.figure(figsize=(12, 6))

    # 绘制三条折线，分别表示累计确诊、累计治愈、累计死亡
    plt.plot(df['tanggal'], df['konfirmasi'], label='累计确诊', color='red', linewidth=2)
    plt.plot(df['tanggal'], df['sembuh'], label='累计治愈', color='green', linewidth=2)
    plt.plot(df['tanggal'], df['meninggal'], label='累计死亡', color='gray', linewidth=2)

    # 设置图表标题、坐标轴标签
    plt.title('印尼COVID-19疫情发展趋势 (2020年2月-6月)', fontsize=14, fontweight='bold')
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('人数', fontsize=12)
    plt.legend(fontsize=11)  # 添加图例
    plt.grid(True, alpha=0.3)  # 添加网格线，透明度0.3

    # 标记重要日期 - 首例确诊
    first_case = df[df['konfirmasi'] > 0].iloc[0]
    plt.axvline(first_case['tanggal'], color='blue', linestyle='--', alpha=0.5)
    plt.text(first_case['tanggal'], plt.ylim()[1] * 0.8, '首例确诊',
             rotation=90, color='blue', alpha=0.7)

    # 旋转x轴标签，避免重叠
    plt.xticks(rotation=45)
    plt.tight_layout()  # 自动调整子图参数
    plt.savefig('1_折线图_发展趋势.png', dpi=150)
    plt.close()  # 关闭当前图形，释放内存
    print("✅ 已保存：1_折线图_发展趋势.png")

    # ========== 2. 柱状图：不同月份对比 ==========
    print("\n📊 绘制柱状图...")
    # 提取月份信息用于分组
    df['月份'] = df['tanggal'].dt.month
    # 按月份分组，计算每月新增确诊总数
    monthly_data = df.groupby('月份')['新增确诊'].sum()

    plt.figure(figsize=(10, 6))
    # 创建柱状图，使用不同颜色区分月份
    bars = plt.bar(monthly_data.index, monthly_data.values,
                   color=['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#CC99FF'])

    # 在柱子上方添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 50,
                 f'{int(height)}', ha='center', va='bottom', fontsize=10)

    plt.title('每月新增确诊病例对比 (2020年)', fontsize=14, fontweight='bold')
    plt.xlabel('月份', fontsize=12)
    plt.ylabel('新增确诊数', fontsize=12)

    # 只显示有数据的月份，使用中文月份标签
    month_labels = {2: '2月', 3: '3月', 4: '4月', 5: '5月', 6: '6月'}
    plt.xticks(list(monthly_data.index), [month_labels[m] for m in monthly_data.index])
    plt.grid(True, alpha=0.3, axis='y')  # 只在y轴方向显示网格

    plt.tight_layout()
    plt.savefig('2_柱状图_月度对比.png', dpi=150)
    plt.close()
    print("✅ 已保存：2_柱状图_月度对比.png")

    # ========== 3. 散点图：检测量与确诊关系 ==========
    print("\n🔵 绘制散点图...")
    # 计算每日新增检测人数（当前日检测数 - 前一日检测数）
    df['新增检测'] = df['jumlah_periksa'].diff().fillna(df['jumlah_periksa'])
    # 确保新增检测数为非负
    df['新增检测'] = df['新增检测'].apply(lambda x: max(0, x))

    plt.figure(figsize=(10, 6))

    # 只取有新增确诊的数据点进行绘制
    plot_data = df[df['新增确诊'] > 0]

    # 创建散点图，x轴为新增检测，y轴为新增确诊
    plt.scatter(plot_data['新增检测'], plot_data['新增确诊'],
                alpha=0.6, color='blue', s=30)  # s参数控制点的大小

    plt.title('每日检测量与新增确诊关系', fontsize=14, fontweight='bold')
    plt.xlabel('每日检测人数', fontsize=12)
    plt.ylabel('每日新增确诊', fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('3_散点图_检测与确诊关系.png', dpi=150)
    plt.close()
    print("✅ 已保存：3_散点图_检测与确诊关系.png")

    # ========== 4. 饼图：病例结构比例 ==========
    print("\n🍰 绘制饼图...")
    latest = df.iloc[-1]  # 获取最后一天的数据

    plt.figure(figsize=(8, 8))

    labels = ['治愈', '死亡', '治疗中']
    sizes = [
        latest['sembuh'],
        latest['meninggal'],
        latest['konfirmasi'] - latest['sembuh'] - latest['meninggal']  # 治疗中 = 累计确诊 - 治愈 - 死亡
    ]
    colors = ['#4CAF50', '#F44336', '#FFC107']
    explode = (0.05, 0.05, 0.05)  # 突出显示每个扇区

    # 绘制饼图
    plt.pie(sizes, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=90)

    plt.title(f'病例结构比例\n(截止 {latest["tanggal"].strftime("%Y-%m-%d")})',
              fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('4_饼图_病例结构.png', dpi=150)
    plt.close()
    print("✅ 已保存：4_饼图_病例结构.png")

    # ========== 5. 箱线图：新增病例分布 ==========
    print("\n📦 绘制箱线图...")
    plt.figure(figsize=(10, 6))

    # 只取疫情开始后的数据（确诊数大于0）
    after_outbreak = df[df['konfirmasi'] > 0]

    # 准备需要绘制的数据列表
    data_to_plot = [
        after_outbreak['新增确诊'],
        after_outbreak['新增治愈'],
        after_outbreak['新增死亡']
    ]
    labels = ['新增确诊', '新增治愈', '新增死亡']

    # 创建箱线图，patch_artist=True允许自定义颜色
    box = plt.boxplot(data_to_plot, labels=labels, patch_artist=True)

    # 为每个箱体设置颜色
    colors = ['lightblue', 'lightgreen', 'lightcoral']
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    plt.title('每日新增病例分布情况 (疫情开始后)', fontsize=14, fontweight='bold')
    plt.ylabel('人数', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')  # 只在y轴显示网格

    plt.tight_layout()
    plt.savefig('5_箱线图_分布情况.png', dpi=150)
    plt.close()
    print("✅ 已保存：5_箱线图_分布情况.png")

    # ========== 6. 直方图：新增确诊分布 ==========
    print("\n📊 绘制直方图...")
    plt.figure(figsize=(10, 6))

    # 绘制新增确诊的分布直方图，分成20个区间
    plt.hist(after_outbreak['新增确诊'], bins=20,
             color='skyblue', edgecolor='black', alpha=0.7)

    # 添加统计线：平均值和中位数
    mean_value = after_outbreak['新增确诊'].mean()
    median_value = after_outbreak['新增确诊'].median()

    plt.axvline(mean_value, color='red', linestyle='dashed', linewidth=2, label=f'平均值: {mean_value:.1f}')
    plt.axvline(median_value, color='green', linestyle='dashed', linewidth=2, label=f'中位数: {median_value:.1f}')

    plt.title('每日新增确诊病例分布直方图', fontsize=14, fontweight='bold')
    plt.xlabel('新增确诊数', fontsize=12)
    plt.ylabel('天数', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('6_直方图_新增确诊分布.png', dpi=150)
    plt.close()
    print("✅ 已保存：6_直方图_新增确诊分布.png")

    # ========== 7. 简单的时间序列子图 ==========
    print("\n📈 绘制综合子图...")
    # 创建2x2的子图布局
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 7.1 新增确诊趋势子图
    axes[0, 0].plot(df['tanggal'], df['新增确诊'], color='red', linewidth=1.5)
    axes[0, 0].fill_between(df['tanggal'], df['新增确诊'], alpha=0.3, color='red')  # 填充区域
    axes[0, 0].set_title('每日新增确诊病例趋势', fontweight='bold')
    axes[0, 0].set_xlabel('日期')
    axes[0, 0].set_ylabel('新增确诊数')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(axis='x', rotation=45)

    # 7.2 死亡率与治愈率趋势子图
    axes[0, 1].plot(df['tanggal'], df['死亡率'], label='死亡率', color='gray', linewidth=2)
    axes[0, 1].plot(df['tanggal'], df['治愈率'], label='治愈率', color='green', linewidth=2)
    axes[0, 1].set_title('死亡率与治愈率趋势', fontweight='bold')
    axes[0, 1].set_xlabel('日期')
    axes[0, 1].set_ylabel('百分比 (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].tick_params(axis='x', rotation=45)

    # 7.3 累计检测与确诊对比子图
    axes[1, 0].plot(df['tanggal'], df['jumlah_periksa'], label='累计检测', color='blue', linewidth=2)
    axes[1, 0].plot(df['tanggal'], df['konfirmasi'], label='累计确诊', color='red', linewidth=2)
    axes[1, 0].set_title('累计检测与确诊对比', fontweight='bold')
    axes[1, 0].set_xlabel('日期')
    axes[1, 0].set_ylabel('人数')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].tick_params(axis='x', rotation=45)

    # 7.4 新增确诊与新增死亡关系散点子图
    scatter = axes[1, 1].scatter(df['新增确诊'], df['新增死亡'],
                                 c=df['死亡率'], cmap='coolwarm',  # 使用颜色映射表示死亡率
                                 alpha=0.6, s=30)  # s为点的大小
    axes[1, 1].set_title('新增确诊 vs 新增死亡关系', fontweight='bold')
    axes[1, 1].set_xlabel('新增确诊数')
    axes[1, 1].set_ylabel('新增死亡数')
    plt.colorbar(scatter, ax=axes[1, 1])  # 添加颜色条
    axes[1, 1].grid(True, alpha=0.3)

    # 添加总标题
    plt.suptitle('印尼COVID-19疫情数据分析', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('7_综合子图分析.png', dpi=150)
    plt.close()
    print("✅ 已保存：7_综合子图分析.png")

    # ========== 8. 面积堆叠图：病例状态演变 ==========
    print("\n📊 绘制面积堆叠图...")
    plt.figure(figsize=(12, 6))

    # 准备数据：计算每日各状态病例数
    # 当前确诊 = 累计确诊 - 累计治愈 - 累计死亡
    df['当前确诊'] = df['konfirmasi'] - df['sembuh'] - df['meninggal']

    # 确保当前确诊数为非负
    df['当前确诊'] = df['当前确诊'].clip(lower=0)

    # 只取疫情开始后的数据
    outbreak_df = df[df['konfirmasi'] > 0].copy()

    if len(outbreak_df) > 0:
        # 创建堆叠面积图
        plt.stackplot(outbreak_df['tanggal'],
                      outbreak_df['当前确诊'],  # 当前治疗中
                      outbreak_df['sembuh'],  # 已治愈
                      outbreak_df['meninggal'],  # 已死亡
                      colors=['#FFA726', '#4CAF50', '#F44336'],
                      alpha=0.8,
                      labels=['治疗中', '已治愈', '已死亡'])

        plt.title('病例状态演变分析 (面积堆叠图)', fontsize=14, fontweight='bold')
        plt.xlabel('日期', fontsize=12)
        plt.ylabel('病例数', fontsize=12)
        plt.legend(loc='upper left', fontsize=11)
        plt.grid(True, alpha=0.3)

        # 添加重要事件标注
        # 标注第一例死亡
        first_death = outbreak_df[outbreak_df['meninggal'] > 0]
        if len(first_death) > 0:
            first_death_date = first_death.iloc[0]['tanggal']
            plt.axvline(first_death_date, color='black', linestyle=':', alpha=0.5)
            plt.text(first_death_date, plt.ylim()[1] * 0.9, '首例死亡',
                     rotation=90, color='black', alpha=0.7, fontsize=10)

        # 标注治愈数超过死亡数的转折点
        for i in range(1, len(outbreak_df)):
            if (outbreak_df.iloc[i]['sembuh'] > outbreak_df.iloc[i]['meninggal'] and
                    outbreak_df.iloc[i - 1]['sembuh'] <= outbreak_df.iloc[i - 1]['meninggal']):
                cross_date = outbreak_df.iloc[i]['tanggal']
                plt.axvline(cross_date, color='green', linestyle='--', alpha=0.5)
                plt.text(cross_date, plt.ylim()[1] * 0.8, '治愈>死亡',
                         rotation=90, color='green', alpha=0.7, fontsize=10)
                break

        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('8_面积堆叠图_病例状态演变.png', dpi=150)
        plt.close()
        print("✅ 已保存：8_面积堆叠图_病例状态演变.png")
    else:
        print("⚠️  无疫情数据，跳过面积堆叠图生成")

    print("\n" + "=" * 50)
    print("🎉 所有图表绘制完成！")
    print("=" * 50)


def interactive_menu():
    """命令行交互菜单"""
    print("\n" + "=" * 50)
    print("印尼COVID-19疫情数据分析系统")
    print("=" * 50)

    df = load_data()

    while True:
        print("\n请选择分析功能:")
        print("1. 查看基本统计信息")
        print("2. 绘制特定时间段的图表")
        print("3. 计算疫情指标")
        print("4. 生成所有静态图表")
        print("5. 启动Web仪表板")
        print("0. 退出系统")

        choice = input("\n请输入选项 (0-5): ").strip()

        if choice == '1':
            show_statistics(df)
        elif choice == '2':
            plot_custom_range(df)
        elif choice == '3':
            calculate_metrics(df)
        elif choice == '4':
            generate_all_charts(df)
        elif choice == '5':
            start_dashboard()
        elif choice == '0':
            print("感谢使用！")
            break
        else:
            print("无效选项，请重新输入！")


def show_statistics(df):
    """显示统计信息"""
    print("\n📊 基本统计信息:")
    print("=" * 40)

    # 计算统计指标
    stats = {
        '总确诊数': df['konfirmasi'].iloc[-1],
        '总治愈数': df['sembuh'].iloc[-1],
        '总死亡数': df['meninggal'].iloc[-1],
        '平均每日新增': df['新增确诊'].mean(),
        '最大单日新增': df['新增确诊'].max(),
        '确诊率(%)': (df['konfirmasi'].iloc[-1] / df['jumlah_periksa'].iloc[-1] * 100),
        '平均死亡率(%)': df['死亡率'].mean(),
        '平均治愈率(%)': df['治愈率'].mean(),
    }

    # 格式化输出统计信息
    for key, value in stats.items():
        if '%' in key:
            print(f"{key}: {value:.2f}")  # 百分比保留2位小数
        else:
            print(f"{key}: {value:,.0f}")  # 整数使用千位分隔符

    # 计算波动率指标
    print(f"\n📊  疫情波动指标:")
    if len(df) > 0:
        # 计算变异系数（标准差/均值）- 衡量数据离散程度
        cv = df['新增确诊'].std() / df['新增确诊'].mean() if df['新增确诊'].mean() > 0 else 0
        print(f"  变异系数（波动程度）: {cv:.3f}")

        # 计算趋势指标 - 使用线性回归分析趋势
        from scipy import stats
        x = np.arange(len(df))  # 时间序列
        y = df['新增确诊'].values  # 新增确诊数据
        slope, _, r_value, _, _ = stats.linregress(x, y)  # 线性回归
        print(f"  新增确诊线性趋势斜率: {slope:.2f}")
        print(f"  趋势拟合R²值: {r_value ** 2:.3f}")  # R²值越接近1说明拟合越好


def plot_custom_range(df):
    """绘制自定义时间范围图表"""
    print(f"\n📅 数据时间范围: {df['tanggal'].min()} 到 {df['tanggal'].max()}")

    # 获取用户输入的时间范围
    start_date = input("输入开始日期 (YYYY-MM-DD): ")
    end_date = input("输入结束日期 (YYYY-MM-DD): ")

    try:
        # 转换为datetime对象
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        # 筛选指定时间范围的数据
        mask = (df['tanggal'] >= start) & (df['tanggal'] <= end)
        filtered_df = df[mask]

        if len(filtered_df) == 0:
            print("该时间段内无数据！")
            return

        print(f"共筛选到 {len(filtered_df)} 天数据")

        # 显示可选的图表类型
        print("\n可选图表类型:")
        print("1. 折线图（趋势）")
        print("2. 柱状图（每日新增）")
        print("3. 散点图（检测vs确诊）")

        chart_type = input("选择图表类型 (1-3): ")

        # 使用Plotly创建交互式图表（需安装plotly库）
        import plotly.express as px

        if chart_type == '1':
            # 绘制多条折线图
            fig = px.line(filtered_df, x='tanggal', y=['konfirmasi', 'sembuh', 'meninggal'],
                          title=f'疫情趋势 ({start_date} 至 {end_date})',
                          labels={'value': '人数', 'variable': '指标'})
        elif chart_type == '2':
            # 绘制柱状图
            fig = px.bar(filtered_df, x='tanggal', y='新增确诊',
                         title=f'每日新增确诊 ({start_date} 至 {end_date})')
        elif chart_type == '3':
            # 绘制散点图，使用颜色和大小表示不同维度
            fig = px.scatter(filtered_df, x='jumlah_periksa', y='konfirmasi',
                             color='死亡率', size='新增确诊',
                             hover_data=['tanggal'],
                             title='检测量与确诊关系')
        else:
            print("无效选择")
            return

        # 在浏览器中显示图表
        fig.show()

        # 询问是否保存为HTML文件
        save = input("是否保存图表？ (y/n): ").lower()
        if save == 'y':
            filename = f"custom_chart_{start_date}_to_{end_date}.html"
            fig.write_html(filename)
            print(f"✅ 图表已保存为 {filename}")

    except Exception as e:
        print(f"错误: {e}")


def calculate_metrics(df):
    """计算疫情指标"""
    print("\n📈 疫情指标计算")
    print("=" * 40)

    from scipy import stats

    # 计算相关系数
    correlations = {
        '确诊与死亡': df['konfirmasi'].corr(df['meninggal']),
        '确诊与治愈': df['konfirmasi'].corr(df['sembuh']),
        '检测与确诊': df['jumlah_periksa'].corr(df['konfirmasi'])
    }

    print("相关系数矩阵:")
    for key, value in correlations.items():
        print(f"  {key}: {value:.3f}")

    # 计算趋势线 - 使用线性回归分析确诊数的增长趋势
    print("\n趋势分析:")
    days = np.arange(len(df))  # 时间序列
    slope, intercept, r_value, p_value, std_err = stats.linregress(days, df['konfirmasi'])
    print(f"  确诊数线性趋势: y = {slope:.2f}x + {intercept:.2f}")
    print(f"  相关系数(R²): {r_value ** 2:.3f}")
    print(f"  P值: {p_value:.6f}")  # P值小于0.05表示趋势显著


def start_dashboard():
    """启动Web仪表板"""
    print("\n🌐 启动Web仪表板...")
    print("正在启动服务器，请稍候...")
    print("启动完成后，请在浏览器中访问: http://localhost:8050")
    print("按 Ctrl+C 停止服务器")

    try:
        # 使用subprocess运行另一个Python脚本（dashboard.py）
        subprocess.run([sys.executable, "dashboard.py"])
    except KeyboardInterrupt:
        print("\n服务器已停止")
    except Exception as e:
        print(f"启动失败: {e}")


def main():
    """主函数"""
    print("\n" + "=" * 50)
    print("COVID-19疫情数据分析系统")
    print("=" * 50)

    # 提供三种使用方式供用户选择
    print("请选择使用方式：")
    print("1. 命令行交互分析（高级用户）")
    print("2. 直接生成所有静态图表")
    print("3. 启动Web仪表板（普通用户）")

    choice = input("\n请输入选项 (1-3): ").strip()

    if choice == '1':
        interactive_menu()  # 启动交互式菜单
    elif choice == '2':
        df = load_data()
        generate_all_charts(df)  # 直接生成所有图表
    elif choice == '3':
        start_dashboard()  # 启动Web仪表板
    else:
        print("无效选择，退出程序")


if __name__ == "__main__":
    main()