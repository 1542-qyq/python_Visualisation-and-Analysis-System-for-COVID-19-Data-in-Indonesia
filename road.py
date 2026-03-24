import pandas as pd
import numpy as np

# 重新读取原始数据
df = pd.read_csv('data/data_infeksi_covid19_indonesia.csv')
df['tanggal'] = pd.to_datetime(df['tanggal'])

print("=== 修复预处理 ===")

# 1. 排序数据
df = df.sort_values('tanggal')

# 2. 计算每日新增（正确方法）
df['新增确诊'] = df['konfirmasi'].diff()
df['新增治愈'] = df['sembuh'].diff()
df['新增死亡'] = df['meninggal'].diff()

# 3. 处理第一天的数据（diff()会使第一天为NaN）
df['新增确诊'] = df['新增确诊'].fillna(df['konfirmasi'])
df['新增治愈'] = df['新增治愈'].fillna(df['sembuh'])
df['新增死亡'] = df['新增死亡'].fillna(df['meninggal'])

# 4. 确保非负（有些修正数据可能有负值）
for col in ['新增确诊', '新增治愈', '新增死亡']:
    df[col] = df[col].clip(lower=0)

# 5. 计算比率（避免除零错误）
df['死亡率'] = df.apply(lambda row:
                       (row['meninggal'] / row['konfirmasi'] * 100)
                       if row['konfirmasi'] > 0 else 0, axis=1)
df['治愈率'] = df.apply(lambda row:
                       (row['sembuh'] / row['konfirmasi'] * 100)
                       if row['konfirmasi'] > 0 else 0, axis=1)

# 6. 填充其他缺失值
df['kasus_perawatan'] = df['kasus_perawatan'].fillna(0)
df['catatan'] = df['catatan'].fillna('')

print("\n=== 检查修复结果 ===")
print("新增确诊列示例值:")
for i in range(5):
    print(f"  第{i+1}天: {df.iloc[i]['新增确诊']}")

# 找到第一例确诊
first_case_idx = df[df['konfirmasi'] > 0].index[0]
print(f"\n第一例确诊在第 {first_case_idx+1} 天: {df.iloc[first_case_idx]['tanggal']}")
print(f"  当日新增: {df.iloc[first_case_idx]['新增确诊']}")
print(f"  累计确诊: {df.iloc[first_case_idx]['konfirmasi']}")

print(f"\n最后一天数据 ({df.iloc[-1]['tanggal']}):")
print(f"  新增确诊: {df.iloc[-1]['新增确诊']}")
print(f"  死亡率: {df.iloc[-1]['死亡率']:.2f}%")
print(f"  治愈率: {df.iloc[-1]['治愈率']:.2f}%")

# 保存修复后的数据
df.to_csv('data_fixed_clean.csv', index=False)
print(f"\n✅ 修复完成！保存为 data_fixed_clean.csv")

# 显示修复后的前几行
print("\n修复后数据示例:")
print(df[['tanggal', 'konfirmasi', '新增确诊', '死亡率', '治愈率']].head(10))

# 检查修复效果
df_fixed = pd.read_csv('data_fixed_clean.csv', parse_dates=['tanggal'])

print("=== 修复后数据验证 ===")
print(f"数据行数: {len(df_fixed)}")
print(f"新增确诊统计:")
print(f"  总新增确诊: {df_fixed['新增确诊'].sum():.0f}")
print(f"  平均每日新增: {df_fixed['新增确诊'].mean():.2f}")
print(f"  最大单日新增: {df_fixed['新增确诊'].max():.0f}")

print(f"\n死亡率范围: {df_fixed['死亡率'].min():.2f}% - {df_fixed['死亡率'].max():.2f}%")
print(f"治愈率范围: {df_fixed['治愈率'].min():.2f}% - {df_fixed['治愈率'].max():.2f}%")

print(f"\n最后一天 ({df_fixed.iloc[-1]['tanggal']}):")
print(f"  累计确诊: {df_fixed.iloc[-1]['konfirmasi']:,}")
print(f"  累计治愈: {df_fixed.iloc[-1]['sembuh']:,}")
print(f"  累计死亡: {df_fixed.iloc[-1]['meninggal']:,}")
print(f"  死亡率: {df_fixed.iloc[-1]['死亡率']:.2f}%")
print(f"  治愈率: {df_fixed.iloc[-1]['治愈率']:.2f}%")