"""
A股波段期权筛选系统 - AKShare版
股票池：沪深300 + 中证500 + 创业板指

运行方式: streamlit run app_cn.py
"""

import streamlit as st
import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="A股波段筛选系统",
    page_icon="🇨🇳",
    layout="wide"
)

# ============================================================
# 常量定义
# ============================================================

# 板块ETF映射（A股行业ETF）
SECTOR_ETFS = {
    '512480': '半导体',
    '512660': '军工',
    '512800': '银行',
    '512170': '医疗',
    '512690': '酒',
    '512980': '传媒',
    '512760': '芯片',
    '512400': '有色',
    '512200': '房地产',
    '512580': '环保',
    '515790': '光伏',
    '516150': '稀土',
    '515030': '新能源车',
    '512010': '医药',
    '515880': '通信',
    '512000': '券商',
}

# 申万行业映射
SECTOR_KEYWORDS = {
    '半导体': ['半导体', '芯片', '集成电路'],
    '军工': ['军工', '航空', '航天', '国防'],
    '银行': ['银行'],
    '医疗': ['医疗', '医药', '生物', '制药'],
    '消费': ['食品', '饮料', '白酒', '家电', '零售'],
    '科技': ['软件', '计算机', '互联网', '电子', '通信'],
    '新能源': ['新能源', '光伏', '锂电', '储能', '风电'],
    '汽车': ['汽车', '新能源车'],
    '金融': ['银行', '证券', '保险', '券商'],
    '地产': ['房地产', '地产'],
    '有色': ['有色', '稀土', '锂', '铜'],
    '化工': ['化工', '化学'],
}


# ============================================================
# 数据获取模块
# ============================================================

@st.cache_data(ttl=3600)
def get_index_stocks(index_code: str) -> list:
    """获取指数成分股"""
    try:
        df = ak.index_stock_cons(symbol=index_code)
        return df['品种代码'].tolist()
    except:
        return []


@st.cache_data(ttl=3600)
def get_stock_pool(pool_name: str) -> list:
    """获取股票池"""
    stocks = []
    
    if pool_name == "沪深300":
        stocks = get_index_stocks("000300")
    elif pool_name == "中证500":
        stocks = get_index_stocks("000905")
    elif pool_name == "创业板指":
        stocks = get_index_stocks("399006")
    elif pool_name == "沪深300 + 中证500":
        hs300 = get_index_stocks("000300")
        zz500 = get_index_stocks("000905")
        stocks = list(set(hs300 + zz500))
    elif pool_name == "沪深300 + 中证500 + 创业板指":
        hs300 = get_index_stocks("000300")
        zz500 = get_index_stocks("000905")
        cyb = get_index_stocks("399006")
        stocks = list(set(hs300 + zz500 + cyb))
    elif pool_name == "创业板指 + 沪深300":
        hs300 = get_index_stocks("000300")
        cyb = get_index_stocks("399006")
        stocks = list(set(hs300 + cyb))
    
    return stocks


@st.cache_data(ttl=300)
def get_stock_data(symbol: str, days: int = 120) -> pd.DataFrame:
    """获取个股日线数据"""
    try:
        df = ak.stock_zh_a_hist(
            symbol=symbol, 
            period="daily", 
            adjust="qfq",
            start_date=(datetime.now() - timedelta(days=days)).strftime('%Y%m%d'),
            end_date=datetime.now().strftime('%Y%m%d')
        )
        
        if df.empty:
            return None
        
        # 重命名列以统一格式
        df = df.rename(columns={
            '日期': 'Date',
            '开盘': 'Open',
            '收盘': 'Close',
            '最高': 'High',
            '最低': 'Low',
            '成交量': 'Volume',
            '成交额': 'Amount',
        })
        
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date')
        df = df.sort_index()
        
        return df
    except Exception as e:
        return None


@st.cache_data(ttl=300)
def get_etf_data(symbol: str, days: int = 90) -> pd.DataFrame:
    """获取ETF日线数据"""
    try:
        df = ak.fund_etf_hist_sina(symbol=f"sz{symbol}" if symbol.startswith('1') else f"sh{symbol}")
        
        if df.empty:
            return None
        
        df = df.rename(columns={
            'date': 'Date',
            'open': 'Open',
            'close': 'Close',
            'high': 'High',
            'low': 'Low',
            'volume': 'Volume',
        })
        
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date')
        df = df.sort_index()
        df = df.tail(days)
        
        return df
    except:
        return None


@st.cache_data(ttl=3600)
def get_stock_info(symbol: str) -> dict:
    """获取股票基本信息"""
    try:
        df = ak.stock_individual_info_em(symbol=symbol)
        info_dict = dict(zip(df['item'], df['value']))
        return {
            'name': info_dict.get('股票简称', symbol),
            'industry': info_dict.get('行业', 'Unknown'),
            'market_cap': info_dict.get('总市值', 0),
        }
    except:
        return {'name': symbol, 'industry': 'Unknown', 'market_cap': 0}


# ============================================================
# 技术指标计算
# ============================================================

def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """计算EMA"""
    return series.ewm(span=period, adjust=False).mean()


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """计算RSI"""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """计算ATR"""
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def calculate_bbands(close: pd.Series, period: int = 20, std: float = 2.0) -> tuple:
    """计算布林带"""
    mid = close.rolling(window=period).mean()
    std_dev = close.rolling(window=period).std()
    upper = mid + std * std_dev
    lower = mid - std * std_dev
    return upper, mid, lower


def calculate_keltner(high: pd.Series, low: pd.Series, close: pd.Series, 
                      period: int = 20, multiplier: float = 1.5) -> tuple:
    """计算肯特纳通道"""
    mid = calculate_ema(close, period)
    atr = calculate_atr(high, low, close, period)
    upper = mid + multiplier * atr
    lower = mid - multiplier * atr
    return upper, mid, lower


# ============================================================
# ETF板块资金流扫描
# ============================================================

def analyze_etf_flow(symbol: str, data: pd.DataFrame) -> dict:
    """分析单个ETF的资金流入信号"""
    try:
        if data is None or data.empty or len(data) < 25:
            return None
        
        df = data.copy()
        
        df['SMA20'] = df['Close'].rolling(20).mean()
        df['SMA50'] = df['Close'].rolling(50).mean()
        df['Vol_SMA20'] = df['Volume'].rolling(20).mean()
        df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
        
        latest = df.iloc[-1]
        prev_5d = df.iloc[-5] if len(df) >= 5 else df.iloc[0]
        prev_20d = df.iloc[-20] if len(df) >= 20 else df.iloc[0]
        
        close = float(latest['Close'])
        sma20 = float(latest['SMA20'])
        sma50 = float(latest['SMA50']) if not pd.isna(latest['SMA50']) else sma20
        volume = float(latest['Volume'])
        vol_sma20 = float(latest['Vol_SMA20'])
        obv_now = float(latest['OBV'])
        obv_5d_ago = float(prev_5d['OBV'])
        
        price_above_sma20 = close > sma20
        price_above_sma50 = close > sma50
        volume_expanding = volume > vol_sma20
        obv_rising = obv_now > obv_5d_ago
        returns_20d = (close / float(prev_20d['Close']) - 1) * 100
        vol_ratio = volume / vol_sma20 if vol_sma20 > 0 else 1
        
        score = sum([price_above_sma20, price_above_sma50, volume_expanding, obv_rising, returns_20d > 0])
        
        if score >= 4:
            flow_status = "流入"
        elif score <= 2:
            flow_status = "流出"
        else:
            flow_status = "中性"
        
        return {
            'ETF': symbol,
            '板块': SECTOR_ETFS.get(symbol, symbol),
            '价格': round(close, 3),
            '>MA20': '✅' if price_above_sma20 else '❌',
            '>MA50': '✅' if price_above_sma50 else '❌',
            '放量': '✅' if volume_expanding else '❌',
            'OBV↑': '✅' if obv_rising else '❌',
            '量比': round(vol_ratio, 2),
            '20日涨幅%': round(returns_20d, 2),
            '评分': score,
            '资金流状态': flow_status,
        }
    except:
        return None


def scan_etf_flows():
    """扫描所有板块ETF"""
    results = []
    for symbol in SECTOR_ETFS.keys():
        data = get_etf_data(symbol)
        if data is not None:
            result = analyze_etf_flow(symbol, data)
            if result:
                results.append(result)
    
    if results:
        df = pd.DataFrame(results)
        df = df.sort_values('评分', ascending=False)
        return df
    return None


def get_sector_flow_status(etf_df: pd.DataFrame) -> dict:
    """从ETF数据生成板块资金流状态字典"""
    if etf_df is None:
        return {}
    
    status_dict = {}
    for _, row in etf_df.iterrows():
        status_dict[row['板块']] = row['资金流状态']
    
    return status_dict


# ============================================================
# 个股技术筛选模块
# ============================================================

def level_0_filter(df: pd.DataFrame, symbol: str) -> tuple:
    """Level 0: 基础过滤"""
    if df is None or df.empty or len(df) < 50:
        return False, "数据不足"
    
    latest = df.iloc[-1]
    close = float(latest['Close'])
    
    # A股不用过滤股价（没有仙股问题）
    
    # 计算20日平均成交额
    df['DollarVol'] = df['Close'] * df['Volume']
    avg_dollar_vol = df['DollarVol'].rolling(20).mean().iloc[-1]
    
    if avg_dollar_vol < 50_000_000:  # 5000万
        return False, f"成交额不足: {avg_dollar_vol/1e8:.2f}亿"
    
    # ATR% >= 2%
    df['ATR'] = calculate_atr(df['High'], df['Low'], df['Close'], 14)
    atr_pct = float(df['ATR'].iloc[-1] / close)
    
    if atr_pct < 0.02:
        return False, f"波动不足: ATR {atr_pct:.1%}"
    
    return True, "通过"


def level_1_classify(df: pd.DataFrame) -> dict:
    """Level 1: 市场状态分类"""
    df['EMA20'] = calculate_ema(df['Close'], 20)
    df['EMA50'] = calculate_ema(df['Close'], 50)
    df['EMA200'] = calculate_ema(df['Close'], 200)
    
    latest = df.iloc[-1]
    close = float(latest['Close'])
    ema20 = float(latest['EMA20'])
    ema50 = float(latest['EMA50'])
    ema200 = float(latest['EMA200']) if not pd.isna(latest['EMA200']) else ema50
    
    if ema20 > ema50 > ema200:
        if close > ema20:
            trend = "强多头"
        else:
            trend = "多头回调"
    elif ema20 < ema50 < ema200:
        if close < ema20:
            trend = "强空头"
        else:
            trend = "空头反弹"
    else:
        trend = "震荡"
    
    if len(df) >= 10:
        ema20_10d_ago = float(df['EMA20'].iloc[-10])
        trend_strength = (ema20 - ema20_10d_ago) / ema20
    else:
        trend_strength = 0
    
    return {
        'trend': trend,
        'trend_strength': trend_strength,
        'close': close,
        'ema20': ema20,
        'ema50': ema50,
        'ema200': ema200,
    }


def level_2_3_signals(df: pd.DataFrame, trend_info: dict) -> tuple:
    """Level 2 & 3: 核心信号检测"""
    signals = []
    direction = "中性"
    
    df['RSI'] = calculate_rsi(df['Close'], 14)
    df['ATR'] = calculate_atr(df['High'], df['Low'], df['Close'], 14)
    df['ATR_Pct'] = df['ATR'] / df['Close']
    
    # 布林带
    df['BB_Upper'], df['BB_Mid'], df['BB_Lower'] = calculate_bbands(df['Close'], 20, 2.0)
    
    # 肯特纳通道
    df['KC_Upper'], df['KC_Mid'], df['KC_Lower'] = calculate_keltner(
        df['High'], df['Low'], df['Close'], 20, 1.5
    )
    
    df['Vol_SMA20'] = df['Volume'].rolling(20).mean()
    
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    
    rsi = float(latest['RSI']) if not pd.isna(latest['RSI']) else 50
    close = float(latest['Close'])
    low = float(latest['Low'])
    volume = float(latest['Volume'])
    vol_sma = float(latest['Vol_SMA20']) if not pd.isna(latest['Vol_SMA20']) else volume
    
    trend = trend_info['trend']
    ema20 = trend_info['ema20']
    
    # ===== 多头信号 =====
    
    if trend in ["强多头", "多头回调"]:
        touched_ema = low <= ema20 * 1.02
        rsi_pullback = 40 < rsi < 55
        
        if touched_ema and rsi_pullback:
            signals.append("🟢 多头回调买点")
            direction = "看多"
    
    if rsi < 30:
        signals.append("🔵 超卖")
        prev_rsi = float(prev['RSI']) if not pd.isna(prev['RSI']) else 50
        if prev_rsi < 30 and rsi > 30:
            signals.append("🔵 超卖反转确认")
        direction = "看多"
    
    # ===== 空头信号 =====
    
    if trend in ["强空头", "空头反弹"] and rsi > 60:
        signals.append("🔴 空头反弹做空点")
        direction = "看空"
    
    if rsi > 70:
        signals.append("🟠 超买")
        if trend in ["强空头", "空头反弹", "震荡"]:
            direction = "看空"
    
    # ===== Squeeze信号 =====
    
    bb_upper = float(latest['BB_Upper']) if not pd.isna(latest['BB_Upper']) else close * 1.1
    bb_lower = float(latest['BB_Lower']) if not pd.isna(latest['BB_Lower']) else close * 0.9
    kc_upper = float(latest['KC_Upper']) if not pd.isna(latest['KC_Upper']) else close * 1.1
    kc_lower = float(latest['KC_Lower']) if not pd.isna(latest['KC_Lower']) else close * 0.9
    
    squeeze_on = (bb_upper < kc_upper) and (bb_lower > kc_lower)
    
    prev_bb_upper = float(prev['BB_Upper']) if not pd.isna(prev['BB_Upper']) else close * 1.1
    prev_bb_lower = float(prev['BB_Lower']) if not pd.isna(prev['BB_Lower']) else close * 0.9
    prev_kc_upper = float(prev['KC_Upper']) if not pd.isna(prev['KC_Upper']) else close * 1.1
    prev_kc_lower = float(prev['KC_Lower']) if not pd.isna(prev['KC_Lower']) else close * 0.9
    prev_squeeze = (prev_bb_upper < prev_kc_upper) and (prev_bb_lower > prev_kc_lower)
    
    if squeeze_on:
        signals.append("⏳ Squeeze蓄势")
    
    if prev_squeeze and not squeeze_on:
        if close > bb_upper:
            signals.append("🔥 Squeeze向上突破")
            direction = "看多"
        elif close < bb_lower:
            signals.append("💥 Squeeze向下突破")
            direction = "看空"
    
    # ===== 成交量异动 =====
    vol_ratio = volume / vol_sma if vol_sma > 0 else 1
    if 1.5 < vol_ratio < 3:
        signals.append("📊 放量")
    elif vol_ratio >= 3:
        signals.append("⚠️ 极端放量")
    
    return signals, direction, {
        'rsi': rsi,
        'atr_pct': float(latest['ATR_Pct']) if not pd.isna(latest['ATR_Pct']) else 0,
        'vol_ratio': vol_ratio,
    }


def calculate_score(trend: str, signals: list, indicators: dict) -> int:
    """Level 4: 综合评分"""
    score = 0
    
    if trend in ["强多头", "强空头"]:
        score += 1
    
    if "🔥 Squeeze向上突破" in signals or "💥 Squeeze向下突破" in signals:
        score += 3
    elif "⏳ Squeeze蓄势" in signals:
        score += 1
    
    if "🟢 多头回调买点" in signals:
        score += 2
    
    if "🔴 空头反弹做空点" in signals:
        score += 2
    
    if "🔵 超卖反转确认" in signals:
        score += 2
    elif "🔵 超卖" in signals:
        score += 1
    
    if 1.5 < indicators.get('vol_ratio', 1) < 3:
        score += 1
    
    if indicators.get('atr_pct', 0) > 0.03:
        score += 1
    
    return score


def match_stock_to_sector(industry: str) -> str:
    """将股票行业映射到板块"""
    if not industry or industry == 'Unknown':
        return "未知"
    
    industry_lower = industry.lower()
    
    for sector, keywords in SECTOR_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in industry_lower or kw in industry:
                return sector
    
    return industry


def determine_wind_direction(signal_direction: str, sector_flow: str) -> str:
    """判断顺风/逆风"""
    if signal_direction == "中性" or sector_flow == "中性" or sector_flow == "未知":
        return "—"
    
    if signal_direction == "看多":
        if sector_flow == "流入":
            return "🌬️ 顺风"
        else:
            return "🌪️ 逆风"
    elif signal_direction == "看空":
        if sector_flow == "流出":
            return "🌬️ 顺风"
        else:
            return "🌪️ 逆风"
    
    return "—"


def screen_single_stock(symbol: str, sector_flow_dict: dict = None) -> dict:
    """筛选单只股票"""
    result = {
        'symbol': symbol,
        'name': symbol,
        'passed': False,
        'reason': '',
        'trend': '',
        'direction': '中性',
        'signals': [],
        'score': 0,
        'rsi': 0,
        'atr_pct': 0,
        'vol_ratio': 0,
        'industry': 'Unknown',
        'mapped_sector': '未知',
        'sector_flow': '未知',
        'wind': '—',
        'price': 0,
    }
    
    df = get_stock_data(symbol)
    if df is None or df.empty:
        result['reason'] = "无法获取数据"
        return result
    
    # Level 0
    passed, reason = level_0_filter(df, symbol)
    if not passed:
        result['reason'] = reason
        return result
    
    # Level 1
    trend_info = level_1_classify(df)
    result['trend'] = trend_info['trend']
    result['price'] = trend_info['close']
    
    # Level 2 & 3
    signals, direction, indicators = level_2_3_signals(df, trend_info)
    result['signals'] = signals
    result['direction'] = direction
    result['rsi'] = indicators['rsi']
    result['atr_pct'] = indicators['atr_pct']
    result['vol_ratio'] = indicators['vol_ratio']
    
    # Level 4
    score = calculate_score(trend_info['trend'], signals, indicators)
    result['score'] = score
    
    # 获取股票信息
    info = get_stock_info(symbol)
    result['name'] = info['name']
    result['industry'] = info['industry']
    
    # 映射到板块
    mapped_sector = match_stock_to_sector(info['industry'])
    result['mapped_sector'] = mapped_sector
    
    # 获取板块资金流状态
    if sector_flow_dict and mapped_sector in sector_flow_dict:
        result['sector_flow'] = sector_flow_dict[mapped_sector]
    else:
        result['sector_flow'] = '未知'
    
    # 判断顺风/逆风
    result['wind'] = determine_wind_direction(direction, result['sector_flow'])
    
    # 判断是否通过
    if len(signals) > 0 and score >= 2:
        result['passed'] = True
        result['reason'] = "通过筛选"
    else:
        result['reason'] = "无有效信号"
    
    return result


# ============================================================
# Streamlit 界面
# ============================================================

def main():
    st.title("🇨🇳 A股波段筛选系统")
    st.caption(f"数据源: AKShare | 更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    
    tab1, tab2, tab3 = st.tabs(["📊 板块资金流", "🔍 个股筛选", "🎯 综合名单"])
    
    # ========== Tab 1: 板块资金流 ==========
    with tab1:
        st.header("板块资金流扫描")
        st.caption("基于行业ETF判断板块资金流向（作为参考）")
        
        if st.button("🔍 扫描板块资金流", key="etf_scan"):
            with st.spinner("正在获取ETF数据..."):
                etf_df = scan_etf_flows()
                
                if etf_df is not None and len(etf_df) > 0:
                    st.session_state['etf_data'] = etf_df
                    st.session_state['sector_flow_dict'] = get_sector_flow_status(etf_df)
                    
                    st.subheader("全部板块排名")
                    display_cols = ['ETF', '板块', '价格', '>MA20', '>MA50', '放量', 'OBV↑', '量比', '20日涨幅%', '评分', '资金流状态']
                    st.dataframe(etf_df[display_cols], use_container_width=True, hide_index=True)
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.subheader("🔥 资金流入")
                        inflow = etf_df[etf_df['资金流状态'] == '流入']
                        for _, row in inflow.iterrows():
                            st.write(f"**{row['板块']}** +{row['20日涨幅%']}%")
                    
                    with col2:
                        st.subheader("⚠️ 资金流出")
                        outflow = etf_df[etf_df['资金流状态'] == '流出']
                        for _, row in outflow.iterrows():
                            st.write(f"**{row['板块']}** {row['20日涨幅%']}%")
                    
                    with col3:
                        st.subheader("➖ 中性")
                        neutral = etf_df[etf_df['资金流状态'] == '中性']
                        for _, row in neutral.iterrows():
                            st.write(f"**{row['板块']}**")
                else:
                    st.warning("ETF数据获取失败，可能是非交易时段")
        
        if 'etf_data' in st.session_state:
            st.success("✅ 板块数据已缓存")
    
    # ========== Tab 2: 个股筛选 ==========
    with tab2:
        st.header("个股技术筛选")
        
        # 股票池选择
        pool_option = st.selectbox(
            "选择股票池",
            ["沪深300", "中证500", "创业板指", "沪深300 + 中证500", "沪深300 + 中证500 + 创业板指", "创业板指 + 沪深300", "自定义输入"]
        )
        
        if pool_option == "自定义输入":
            ticker_input = st.text_area(
                "输入股票代码（逗号分隔，如: 600519,000001,300750）",
                value="600519,000001,300750",
                height=100
            )
            symbols = [t.strip() for t in ticker_input.split(',') if t.strip()]
        else:
            symbols = get_stock_pool(pool_option)
            st.info(f"已选择 **{pool_option}**，共 {len(symbols)} 只股票")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            min_score = st.slider("最低评分", 0, 5, 2)
        with col2:
            direction_filter = st.selectbox("信号方向", ["全部", "看多", "看空"])
        with col3:
            wind_filter = st.selectbox("顺风/逆风", ["全部", "顺风", "逆风"])
        
        if st.button("🔍 开始筛选", key="stock_scan"):
            if not symbols:
                st.warning("请输入至少一个股票代码")
            else:
                sector_flow_dict = st.session_state.get('sector_flow_dict', {})
                if not sector_flow_dict:
                    st.info("💡 提示：先在「板块资金流」Tab扫描，可获得顺风/逆风标记")
                
                progress = st.progress(0)
                status_text = st.empty()
                results = []
                
                for i, symbol in enumerate(symbols):
                    progress.progress((i + 1) / len(symbols))
                    status_text.text(f"正在筛选: {symbol} ({i+1}/{len(symbols)})")
                    result = screen_single_stock(symbol, sector_flow_dict)
                    results.append(result)
                
                progress.empty()
                status_text.empty()
                
                results_df = pd.DataFrame(results)
                st.session_state['stock_results'] = results_df
                
                # 过滤
                filtered = results_df[results_df['passed'] == True].copy()
                
                if min_score > 0:
                    filtered = filtered[filtered['score'] >= min_score]
                
                if direction_filter == "看多":
                    filtered = filtered[filtered['direction'] == '看多']
                elif direction_filter == "看空":
                    filtered = filtered[filtered['direction'] == '看空']
                
                if wind_filter == "顺风":
                    filtered = filtered[filtered['wind'].str.contains('顺风')]
                elif wind_filter == "逆风":
                    filtered = filtered[filtered['wind'].str.contains('逆风')]
                
                st.subheader(f"筛选结果 ({len(filtered)}/{len(results)})")
                
                if len(filtered) > 0:
                    filtered = filtered.sort_values('score', ascending=False)
                    
                    display_df = filtered[['symbol', 'name', 'price', 'direction', 'trend', 'score', 
                                          'rsi', 'atr_pct', 'vol_ratio', 'mapped_sector', 
                                          'sector_flow', 'wind', 'signals']].copy()
                    
                    display_df['price'] = display_df['price'].apply(lambda x: f"¥{x:.2f}")
                    display_df['atr_pct'] = display_df['atr_pct'].apply(lambda x: f"{x:.1%}")
                    display_df['vol_ratio'] = display_df['vol_ratio'].apply(lambda x: f"{x:.2f}")
                    display_df['rsi'] = display_df['rsi'].apply(lambda x: f"{x:.1f}")
                    display_df['signals'] = display_df['signals'].apply(lambda x: ' | '.join(x) if x else '-')
                    
                    display_df.columns = ['代码', '名称', '价格', '方向', '趋势', '评分', 
                                         'RSI', 'ATR%', '量比', '板块', '板块资金流', '顺逆风', '信号']
                    
                    st.dataframe(display_df, use_container_width=True, hide_index=True, height=400)
                    
                    csv = display_df.to_csv(index=False).encode('utf-8-sig')
                    st.download_button(
                        "📥 下载CSV",
                        csv,
                        f"a_stock_screen_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                        "text/csv"
                    )
                else:
                    st.warning("无符合条件的股票")
                
                with st.expander("查看未通过筛选的股票"):
                    failed = results_df[results_df['passed'] == False]
                    if len(failed) > 0:
                        st.dataframe(failed[['symbol', 'name', 'reason']], use_container_width=True, hide_index=True)
    
    # ========== Tab 3: 综合名单 ==========
    with tab3:
        st.header("综合筛选名单")
        
        if 'stock_results' not in st.session_state:
            st.info("请先在「个股筛选」Tab完成筛选")
        else:
            stock_df = st.session_state['stock_results']
            passed = stock_df[stock_df['passed'] == True].copy()
            passed = passed.sort_values('score', ascending=False)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🟢 看多信号")
                bullish = passed[passed['direction'] == '看多']
                
                if len(bullish) > 0:
                    for _, row in bullish.iterrows():
                        wind_icon = row['wind']
                        flow_info = f"板块{row['sector_flow']}" if row['sector_flow'] != '未知' else ""
                        
                        with st.container():
                            st.markdown(f"""
                            **{row['symbol']} {row['name']}** ¥{row['price']:.2f} | 评分: {row['score']}  
                            {row['trend']} | {row['mapped_sector']} {flow_info} {wind_icon}  
                            信号: {' '.join(row['signals'])}
                            """)
                            st.divider()
                else:
                    st.write("无")
            
            with col2:
                st.subheader("🔴 看空信号")
                bearish = passed[passed['direction'] == '看空']
                
                if len(bearish) > 0:
                    for _, row in bearish.iterrows():
                        wind_icon = row['wind']
                        flow_info = f"板块{row['sector_flow']}" if row['sector_flow'] != '未知' else ""
                        
                        with st.container():
                            st.markdown(f"""
                            **{row['symbol']} {row['name']}** ¥{row['price']:.2f} | 评分: {row['score']}  
                            {row['trend']} | {row['mapped_sector']} {flow_info} {wind_icon}  
                            信号: {' '.join(row['signals'])}
                            """)
                            st.divider()
                else:
                    st.write("无")
            
            # 统计
            st.subheader("📈 统计")
            stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
            with stat_col1:
                st.metric("总通过", len(passed))
            with stat_col2:
                st.metric("看多", len(bullish))
            with stat_col3:
                st.metric("看空", len(bearish))
            with stat_col4:
                tailwind = len(passed[passed['wind'].str.contains('顺风')])
                st.metric("顺风", tailwind)
    
    # ========== 侧边栏 ==========
    with st.sidebar:
        st.header("📖 使用说明")
        st.markdown("""
        **筛选流程:**
        1. **板块资金流** → 扫描行业ETF
        2. **个股筛选** → 选择股票池筛选
        3. **综合名单** → 查看多空分类
        
        ---
        
        **股票池:**
        - 沪深300: 大盘蓝筹
        - 中证500: 中盘成长
        - 创业板指: 科创成长
        
        ---
        
        **信号说明:**
        - 🟢 多头回调买点
        - 🔵 超卖 / 反转
        - 🔴 空头反弹做空
        - 🔥 Squeeze向上突破
        - 💥 Squeeze向下突破
        - ⏳ Squeeze蓄势
        
        ---
        
        **顺风/逆风:**
        - 🌬️ 顺风 = 信号方向与板块资金流一致
        - 🌪️ 逆风 = 信号方向与板块资金流相反
        """)


if __name__ == "__main__":
    main()
