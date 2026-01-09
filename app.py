import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import pdist, squareform
import io
import zipfile
import base64
from adjustText import adjust_text
import warnings
warnings.filterwarnings('ignore')

# Настройка страницы Streamlit
st.set_page_config(
    page_title="📊 Interactive Term Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Настройки стиля по умолчанию для научных статей
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.weight': 'normal',
    'axes.titleweight': 'bold',
    'axes.labelweight': 'bold',
    'axes.linewidth': 1.5,
    'axes.edgecolor': 'black',
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'figure.edgecolor': 'black',
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'black',
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'grid.color': '#E0E0E0',
    'grid.linewidth': 0.5,
    'legend.frameon': True,
    'legend.framealpha': 1.0,
    'legend.edgecolor': 'black',
    'legend.fontsize': 9,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
})

# Заголовок приложения
st.title("📊 INTERACTIVE TERM ANALYZER FOR SCIENTIFIC PAPERS")
st.markdown("---")

def parse_data(input_text, uploaded_file=None):
    """Parse data from text or file"""
    try:
        df = None
        
        if uploaded_file is not None:
            # Read from uploaded file
            try:
                # Try different delimiters
                for delimiter in ['\t', ',', ';']:
                    try:
                        uploaded_file.seek(0)
                        temp_df = pd.read_csv(uploaded_file, delimiter=delimiter)
                        if len(temp_df.columns) >= 3:  # Minimum 3 columns
                            df = temp_df
                            st.success(f"✅ Parsed with delimiter: '{delimiter}'")
                            break
                    except Exception as e:
                        continue
            except Exception as e:
                st.error(f"Error reading file: {str(e)}")
                return None
        
        elif input_text and input_text.strip():
            # Read from text field
            for delimiter in ['\t', ',', ';']:
                try:
                    temp_df = pd.read_csv(io.StringIO(input_text), delimiter=delimiter)
                    if len(temp_df.columns) >= 3:  # Minimum 3 columns
                        df = temp_df
                        st.success(f"✅ Parsed with delimiter: '{delimiter}'")
                        break
                except Exception as e:
                    continue
        
        if df is None or len(df) == 0:
            st.error("❌ No data could be parsed")
            return None
        
        # Standardize column names
        column_mapping = {
            'Term': 'Term',
            'Type': 'Type',
            'Analyzed count': 'Analyzed_count',
            'Reference count': 'Reference_count', 
            'Citing Count': 'Citing_count',
            'Analyzed norm count': 'Analyzed_norm',
            'Reference norm count': 'Reference_norm',
            'Citing norm Count': 'Citing_norm',
            'Total norm count': 'Total_norm',
            'First_Year': 'First_Year',
            'Peak_Year': 'Peak_Year',
            'Recent_5_Years_Count': 'Recent_5_Years',
            'Recent_5_Years': 'Recent_5_Years'
        }
        
        # Clean column names
        df.columns = [str(col).strip() for col in df.columns]
        
        # Apply mapping
        for old_col, new_col in column_mapping.items():
            if old_col in df.columns:
                df.rename(columns={old_col: new_col}, inplace=True)
        
        # Ensure numeric columns have correct type
        numeric_cols = ['Analyzed_count', 'Reference_count', 'Citing_count', 
                       'Analyzed_norm', 'Reference_norm', 'Citing_norm', 
                       'Total_norm', 'First_Year', 'Peak_Year', 'Recent_5_Years']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Remove rows with missing values in key columns
        required_cols = []
        if 'Term' in df.columns:
            required_cols.append('Term')
        if 'Total_norm' in df.columns:
            required_cols.append('Total_norm')
        
        if required_cols:
            df = df.dropna(subset=required_cols)
        
        if len(df) == 0:
            st.error("❌ No data after cleaning")
            return None
        
        # Reset index
        df = df.reset_index(drop=True)
        
        # Add calculated columns with safety checks
        if 'First_Year' in df.columns:
            # Ensure First_Year is valid
            df['First_Year'] = pd.to_numeric(df['First_Year'], errors='coerce')
            valid_years = df['First_Year'].dropna()
            if len(valid_years) > 0:
                df['Age'] = 2025 - df['First_Year']
                df['Age'] = df['Age'].clip(lower=1)  # Minimum 1 year
            else:
                df['Age'] = np.nan
        
        if 'Recent_5_Years' in df.columns and 'Age' in df.columns:
            # Safe division
            df['Activity_Rate'] = np.where(
                df['Age'].fillna(1) > 0,
                df['Recent_5_Years'] / df['Age'].replace(0, 1),
                0
            )
        
        if 'Citing_norm' in df.columns and 'Reference_norm' in df.columns:
            # Safe division
            df['Citing_Reference_Ratio'] = np.where(
                df['Reference_norm'].fillna(0.001) != 0,
                df['Citing_norm'] / df['Reference_norm'].replace(0, 0.001),
                0
            )
        
        # Limit data size
        if len(df) > 5000:
            if 'Total_norm' in df.columns:
                df = df.nlargest(5000, 'Total_norm')
                st.warning(f"⚠️ Data limited to 5000 rows (top 5000 by Total_norm)")
            else:
                df = df.head(5000)
                st.warning(f"⚠️ Data limited to 5000 rows (first 5000)")
        
        st.success(f"✅ Successfully parsed {len(df)} rows with {len(df.columns)} columns")
        return df
    
    except Exception as e:
        st.error(f"❌ Error parsing data: {str(e)}")
        return None

def create_insights_report(df, top_n):
    """Create text report with insights"""
    report = []
    report.append("="*70)
    report.append("📊 TERM ANALYSIS REPORT")
    report.append("="*70)
    
    # General statistics
    report.append(f"\n📈 GENERAL STATISTICS:")
    report.append(f"   • Total terms: {len(df):,}")
    
    if 'Type' in df.columns:
        unique_types = df['Type'].dropna().unique()
        if len(unique_types) > 0:
            type_list = ', '.join([str(t) for t in unique_types[:5]])
            if len(unique_types) > 5:
                type_list += f'... (+{len(unique_types)-5} more)'
            report.append(f"   • Term types: {type_list}")
        else:
            report.append(f"   • Term types: None available")
    else:
        report.append(f"   • Term types: Not available")
    
    if 'First_Year' in df.columns and 'Peak_Year' in df.columns:
        first_years = df['First_Year'].dropna()
        peak_years = df['Peak_Year'].dropna()
        if len(first_years) > 0 and len(peak_years) > 0:
            min_year = int(first_years.min())
            max_year = int(peak_years.max())
            report.append(f"   • Year range: {min_year} - {max_year}")
    
    if 'Total_norm' in df.columns:
        total_norm_vals = df['Total_norm'].dropna()
        if len(total_norm_vals) > 0:
            report.append(f"   • Average Total_norm: {total_norm_vals.mean():.4f}")
    
    # Top terms by different metrics
    report.append(f"\n🏆 TOP-{min(top_n, len(df))} TERMS BY KEY METRICS:")
    
    # By Total_norm
    if 'Total_norm' in df.columns and len(df) > 0:
        top_n_actual = min(top_n, len(df))
        top_total = df.nlargest(top_n_actual, 'Total_norm')
        if len(top_total) > 0:
            report.append(f"\n   1. By Total_norm (overall significance):")
            display_cols = ['Term', 'Total_norm']
            if 'Type' in top_total.columns:
                display_cols = ['Term', 'Type', 'Total_norm']
            
            top_total_display = top_total[display_cols].head(5)
            for idx, row in top_total_display.iterrows():
                term = row['Term'] if 'Term' in row else f"Row {idx}"
                if 'Type' in row:
                    type_val = row['Type']
                    if pd.isna(type_val):
                        type_val = "Unknown"
                    report.append(f"      {term} ({type_val}): {row['Total_norm']:.4f}")
                else:
                    report.append(f"      {term}: {row['Total_norm']:.4f}")
    
    # By Recent_5_Years
    if 'Recent_5_Years' in df.columns and len(df) > 0:
        top_n_actual = min(top_n, len(df))
        top_recent = df.nlargest(top_n_actual, 'Recent_5_Years')
        if len(top_recent) > 0:
            report.append(f"\n   2. By Recent_5_Years (recency):")
            display_cols = ['Term', 'Recent_5_Years']
            if 'Type' in top_recent.columns:
                display_cols = ['Term', 'Type', 'Recent_5_Years']
            
            top_recent_display = top_recent[display_cols].head(5)
            for idx, row in top_recent_display.iterrows():
                term = row['Term'] if 'Term' in row else f"Row {idx}"
                if 'Type' in row:
                    type_val = row['Type']
                    if pd.isna(type_val):
                        type_val = "Unknown"
                    report.append(f"      {term} ({type_val}): {row['Recent_5_Years']:.0f}")
                else:
                    report.append(f"      {term}: {row['Recent_5_Years']:.0f}")
    
    # By Activity_Rate
    if 'Activity_Rate' in df.columns and 'Age' in df.columns and len(df) > 0:
        top_n_actual = min(top_n, len(df))
        top_activity = df.nlargest(top_n_actual, 'Activity_Rate')
        if len(top_activity) > 0:
            report.append(f"\n   3. By Activity_Rate (intensity):")
            display_cols = ['Term', 'Activity_Rate', 'Age']
            if 'Type' in top_activity.columns:
                display_cols = ['Term', 'Type', 'Activity_Rate', 'Age']
            
            top_activity_display = top_activity[display_cols].head(5)
            for idx, row in top_activity_display.iterrows():
                term = row['Term'] if 'Term' in row else f"Row {idx}"
                age = row['Age'] if 'Age' in row else 0
                if 'Type' in row:
                    type_val = row['Type']
                    if pd.isna(type_val):
                        type_val = "Unknown"
                    report.append(f"      {term} ({type_val}, age {int(age)} years): {row['Activity_Rate']:.2f}")
                else:
                    report.append(f"      {term} (age {int(age)} years): {row['Activity_Rate']:.2f}")
    
    # Statistics by type
    report.append(f"\n📊 STATISTICS BY TERM TYPE:")
    if 'Type' in df.columns and len(df) > 0:
        type_stats = df.groupby('Type').agg({
            'Total_norm': ['count', 'mean', 'sum'] if 'Total_norm' in df.columns else pd.Series([len(df)]*3),
            'Recent_5_Years': 'mean' if 'Recent_5_Years' in df.columns else pd.Series([0])
        }).round(3)
        
        for type_name, stats in type_stats.iterrows():
            if isinstance(type_name, str) and len(type_name) > 0:
                if ('Total_norm', 'count') in stats.index:
                    count = int(stats[('Total_norm', 'count')])
                    if ('Total_norm', 'mean') in stats.index:
                        mean_val = stats[('Total_norm', 'mean')]
                        report.append(f"   • {type_name}: {count} terms, mean Total_norm: {mean_val:.3f}")
                    else:
                        report.append(f"   • {type_name}: {count} terms")
    
    # Correlations
    report.append(f"\n🔗 KEY CORRELATIONS:")
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) > 1:
        corr_matrix = numeric_df.corr()
        # Strongest correlations
        strong_corr = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.5:
                    strong_corr.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))
        
        if strong_corr:
            for col1, col2, corr in strong_corr[:5]:
                report.append(f"   • {col1} ↔ {col2}: {corr:.3f}")
        else:
            report.append("   • No strong correlations (>0.5) found")
    
    return "\n".join(report)

def add_labels_with_strategy(ax, x_coords, y_coords, labels, strategy='smart', sizes=None):
    """Add labels to plot with different strategies to avoid overlap"""
    
    # Check if we have data
    if len(x_coords) == 0 or len(y_coords) == 0 or len(labels) == 0:
        return ax
    
    # Convert to numpy arrays
    x_coords = np.array(x_coords)
    y_coords = np.array(y_coords)
    labels = np.array(labels)
    
    if strategy == 'all':
        # All labels - may overlap
        for i in range(min(len(x_coords), len(y_coords), len(labels))):
            if i < len(labels):
                try:
                    ax.annotate(str(labels[i]), xy=(x_coords[i], y_coords[i]), xytext=(5, 5), 
                               textcoords='offset points', fontsize=8, alpha=0.8)
                except:
                    continue

    elif strategy == 'top':
        # Only top labels (largest sizes or values)
        if sizes is not None and len(sizes) == len(labels) and len(labels) > 0:
            # Sort by size and label top 30%
            n_labels = max(3, min(len(labels), len(labels) // 3))
            try:
                # Convert sizes to numpy array
                sizes_array = np.array(sizes)
                # Get indices of top sizes
                indices = np.argsort(sizes_array)[-n_labels:]
                
                for idx in indices:
                    if 0 <= idx < len(labels) and idx < len(x_coords) and idx < len(y_coords):
                        try:
                            ax.annotate(str(labels[idx]), xy=(x_coords[idx], y_coords[idx]), 
                                       xytext=(5, 5), textcoords='offset points', 
                                       fontsize=8, alpha=0.8, fontweight='bold')
                        except:
                            continue
            except:
                # Fallback: label first few
                n_labels = min(5, len(labels))
                for i in range(n_labels):
                    if i < len(labels) and i < len(x_coords) and i < len(y_coords):
                        try:
                            ax.annotate(str(labels[i]), xy=(x_coords[i], y_coords[i]), 
                                       xytext=(5, 5), textcoords='offset points', 
                                       fontsize=8, alpha=0.8)
                        except:
                            continue
    
    elif strategy == 'manual':
        # Manual placement with different directions
        directions = [
            (10, 10),   # NE
            (10, -10),  # SE
            (-10, 10),  # NW
            (-10, -10), # SW
            (15, 0),    # E
            (-15, 0),   # W
            (0, 15),    # N
            (0, -15)    # S
        ]
        
        used_positions = []
        for i in range(min(len(x_coords), len(y_coords), len(labels))):
            if i >= len(labels):
                break
                
            x, y = x_coords[i], y_coords[i]
            label = str(labels[i])
            
            # Try different directions
            for dx, dy in directions:
                text_pos = (x + dx, y + dy)
                
                # Check if this position is too close to others
                too_close = False
                for used_pos in used_positions:
                    if len(used_pos) >= 2:
                        dist = np.sqrt((text_pos[0] - used_pos[0])**2 + (text_pos[1] - used_pos[1])**2)
                        if dist < 20:  # Minimum distance
                            too_close = True
                            break
                
                if not too_close:
                    try:
                        ax.annotate(label, xy=(x, y), xytext=(dx, dy),
                                   textcoords='offset points', fontsize=8, alpha=0.8,
                                   arrowprops=dict(arrowstyle='-', color='gray', alpha=0.3, lw=0.5))
                        used_positions.append(text_pos)
                        break
                    except:
                        continue
    
    elif strategy == 'smart':
        # Smart placement using adjustText
        try:
            texts = []
            for i in range(min(len(x_coords), len(y_coords), len(labels))):
                if i >= len(labels):
                    break
                try:
                    texts.append(ax.text(x_coords[i], y_coords[i], str(labels[i]), fontsize=8, alpha=0.8))
                except:
                    continue
            
            if texts:
                adjust_text(texts, arrowprops=dict(arrowstyle='-', color='gray', alpha=0.3, lw=0.5))
        except:
            # Fallback to manual strategy
            add_labels_with_strategy(ax, x_coords, y_coords, labels, 'manual', sizes)
    
    return ax

def create_all_plots(df, top_n=20, label_strategy='smart', plot_settings=None):
    """Create all plots with customizable settings"""
    
    # Use default settings if none provided
    if plot_settings is None:
        plot_settings = {}
    
    # Default settings for scientific paper style
    default_settings = {
        'title_fontsize': 14,
        'label_fontsize': 12,
        'tick_fontsize': 10,
        'legend_fontsize': 9,
        'cmap': 'viridis',
        'scatter_color': '#0000FF',
        'line_color': '#000000',
        'grid_alpha': 0.3,
        'axis_linewidth': 1.5
    }
    
    # Merge with user settings
    settings = {**default_settings, **plot_settings}
    
    plots = {}
    
    # Make sure we have enough data
    if df is None or len(df) == 0:
        st.error("❌ No data to plot")
        return plots
    
    # Check if Total_norm exists
    if 'Total_norm' not in df.columns:
        st.error("❌ Total_norm column required for plots")
        return plots
    
    # Prepare top data with safety checks
    top_n_actual = min(top_n, len(df))
    if top_n_actual == 0:
        st.error("❌ No data for top selection")
        return plots
    
    top_df = df.nlargest(top_n_actual, 'Total_norm').copy()
    
    # Reset index to avoid index errors
    top_df = top_df.reset_index(drop=True)
    
    # 1. Bubble plot "Significance vs Recency"
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    
    # Apply scientific paper style
    ax1.set_facecolor('white')
    fig1.patch.set_facecolor('white')
    ax1.spines['bottom'].set_linewidth(settings['axis_linewidth'])
    ax1.spines['left'].set_linewidth(settings['axis_linewidth'])
    ax1.spines['top'].set_linewidth(settings['axis_linewidth'])
    ax1.spines['right'].set_linewidth(settings['axis_linewidth'])
    ax1.spines['bottom'].set_color('black')
    ax1.spines['left'].set_color('black')
    ax1.spines['top'].set_color('black')
    ax1.spines['right'].set_color('black')
    
    # Check if we have required columns
    has_total_norm = 'Total_norm' in top_df.columns
    has_recent_years = 'Recent_5_Years' in top_df.columns
    has_reference_norm = 'Reference_norm' in top_df.columns
    
    if has_total_norm:
        # Create a color map for types
        if 'Type' in top_df.columns:
            # Filter out NaN types
            valid_types = top_df['Type'].dropna()
            if len(valid_types) > 0:
                type_categories = valid_types.astype('category')
                unique_categories = type_categories.cat.categories
                
                if len(unique_categories) > 0:
                    # Use selected colormap
                    if 'cmap' in settings:
                        colors = plt.cm.get_cmap(settings['cmap'])(np.linspace(0, 1, len(unique_categories)))
                    else:
                        colors = plt.cm.Set2(np.linspace(0, 1, len(unique_categories)))
                    color_dict = dict(zip(unique_categories, colors))
                    
                    # Plot each type separately for legend
                    for type_name in unique_categories:
                        type_data = top_df[top_df['Type'] == type_name]
                        if len(type_data) > 0:
                            x_data = type_data['Total_norm'].values
                            
                            if has_recent_years:
                                y_data = type_data['Recent_5_Years'].values
                            else:
                                y_data = np.zeros(len(type_data))
                            
                            # Calculate sizes safely
                            if has_reference_norm:
                                sizes = type_data['Reference_norm'].values * 800 + 100
                            else:
                                sizes = np.ones(len(type_data)) * 100
                            
                            if len(x_data) > 0 and len(y_data) > 0 and len(sizes) > 0:
                                ax1.scatter(
                                    x=x_data,
                                    y=y_data,
                                    s=sizes,
                                    c=[color_dict[type_name]],
                                    alpha=0.7,
                                    edgecolors='black',
                                    linewidth=0.5,
                                    label=type_name
                                )
            else:
                # No valid types, plot all with selected color
                x_data = top_df['Total_norm'].values
                y_data = top_df['Recent_5_Years'].values if has_recent_years else np.zeros(len(top_df))
                sizes = top_df['Reference_norm'].values * 800 + 100 if has_reference_norm else np.ones(len(top_df)) * 100
                
                ax1.scatter(
                    x=x_data,
                    y=y_data,
                    s=sizes,
                    c=settings.get('scatter_color', '#0000FF'),
                    alpha=0.7,
                    edgecolors='black',
                    linewidth=0.5
                )
        else:
            # No Type column
            x_data = top_df['Total_norm'].values
            y_data = top_df['Recent_5_Years'].values if has_recent_years else np.zeros(len(top_df))
            sizes = top_df['Reference_norm'].values * 800 + 100 if has_reference_norm else np.ones(len(top_df)) * 100
            
            if len(x_data) > 0 and len(y_data) > 0 and len(sizes) > 0:
                ax1.scatter(
                    x=x_data,
                    y=y_data,
                    s=sizes,
                    c=settings.get('scatter_color', '#0000FF'),
                    alpha=0.7,
                    edgecolors='black',
                    linewidth=0.5
                )
    else:
        ax1.text(0.5, 0.5, 'Total_norm column required for bubble plot', 
                ha='center', va='center', transform=ax1.transAxes, fontsize=12)
        ax1.set_title('Bubble Plot (Data Missing)', fontsize=settings['title_fontsize'], fontweight='bold')
    
    # Add labels with selected strategy
    if has_total_norm and len(top_df) > 0:
        x_coords = top_df['Total_norm'].values
    else:
        x_coords = np.zeros(len(top_df))
    
    if has_recent_years and len(top_df) > 0:
        y_coords = top_df['Recent_5_Years'].values
    else:
        y_coords = np.zeros(len(top_df))
    
    if 'Term' in top_df.columns:
        labels = top_df['Term'].astype(str).values
    else:
        labels = [f"Term_{i}" for i in range(len(top_df))]
    
    if has_reference_norm and len(top_df) > 0:
        sizes_for_labels = top_df['Reference_norm'].values
    else:
        sizes_for_labels = np.ones(len(top_df))
    
    # Check we have data for labels
    if len(x_coords) > 0 and len(y_coords) > 0 and len(labels) > 0:
        add_labels_with_strategy(ax1, x_coords, y_coords, labels, label_strategy, sizes_for_labels)
    
    ax1.set_xlabel('Total Norm Count (Overall Significance)', fontsize=settings['label_fontsize'], fontweight='bold')
    ax1.set_ylabel('Recent 5 Years Count (Recency)', fontsize=settings['label_fontsize'], fontweight='bold')
    ax1.set_title(f'Bubble Plot: Significance vs Recency (Top-{len(top_df)})', 
                  fontsize=settings['title_fontsize'], fontweight='bold', pad=20)
    ax1.grid(True, alpha=settings['grid_alpha'], linestyle='--')
    
    # Set tick label sizes
    ax1.tick_params(axis='both', which='major', labelsize=settings['tick_fontsize'])
    
    # Add legend if we have types
    if 'Type' in top_df.columns:
        valid_types = top_df['Type'].dropna().unique()
        if len(valid_types) > 0 and len(valid_types) <= 10:
            ax1.legend(title='Term Type', title_fontsize=settings['legend_fontsize']+1, 
                      fontsize=settings['legend_fontsize'],
                      loc='best', frameon=True, framealpha=1.0, edgecolor='black')
    
    plots['1_bubble_plot'] = fig1
    
    # 2. Grouped bar chart "Source Profile"
    fig2, ax2 = plt.subplots(figsize=(14, 10))
    
    # Apply scientific paper style
    ax2.set_facecolor('white')
    fig2.patch.set_facecolor('white')
    ax2.spines['bottom'].set_linewidth(settings['axis_linewidth'])
    ax2.spines['left'].set_linewidth(settings['axis_linewidth'])
    ax2.spines['top'].set_linewidth(settings['axis_linewidth'])
    ax2.spines['right'].set_linewidth(settings['axis_linewidth'])
    ax2.spines['bottom'].set_color('black')
    ax2.spines['left'].set_color('black')
    ax2.spines['top'].set_color('black')
    ax2.spines['right'].set_color('black')
    
    # Prepare data for grouped bar chart
    bar_columns = ['Analyzed_norm', 'Reference_norm', 'Citing_norm']
    available_cols = [col for col in bar_columns if col in top_df.columns]
    
    if len(available_cols) >= 2 and len(top_df) > 0:
        # Get data for plotting
        plot_data = top_df[['Term'] + available_cols].copy()
        plot_data = plot_data.set_index('Term')
        
        # Ensure all data is numeric
        for col in available_cols:
            plot_data[col] = pd.to_numeric(plot_data[col], errors='coerce').fillna(0)
        
        x = np.arange(len(plot_data))
        width = 0.8 / len(available_cols)
        
        # Use color palette from settings or default
        colors_bar = ['#E74C3C', '#3498DB', '#2ECC71', '#9B59B6', '#F39C12']
        for i, col in enumerate(available_cols):
            offset = width * (i - len(available_cols)/2 + 0.5)
            values = plot_data[col].values
            
            if len(values) > 0:
                bars = ax2.bar(x + offset, values, width, 
                             label=col.replace('_norm', ''), 
                             alpha=0.8, color=colors_bar[i % len(colors_bar)], 
                             edgecolor='black')
        
        ax2.set_xlabel('Terms', fontsize=settings['label_fontsize'], fontweight='bold')
        ax2.set_ylabel('Normalized Value', fontsize=settings['label_fontsize'], fontweight='bold')
        ax2.set_title(f'Source Profile for Top-{len(top_df)} Terms', 
                      fontsize=settings['title_fontsize'], fontweight='bold', pad=20)
        ax2.set_xticks(x)
        
        # Set tick label sizes
        ax2.tick_params(axis='both', which='major', labelsize=settings['tick_fontsize'])
        
        # Use full term names with word wrapping
        x_labels = []
        for t in plot_data.index:
            if isinstance(t, str):
                # Add newline for long terms (every 15 characters)
                words = str(t).split()
                wrapped_label = ''
                current_line = ''
                for word in words:
                    if len(current_line + ' ' + word) <= 20:
                        current_line += ' ' + word if current_line else word
                    else:
                        wrapped_label += current_line + '\n'
                        current_line = word
                wrapped_label += current_line
                x_labels.append(wrapped_label)
            else:
                x_labels.append(str(t))
        
        ax2.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=settings['tick_fontsize']-1)
        ax2.legend(title='Source Type', fontsize=settings['legend_fontsize'], 
                  title_fontsize=settings['legend_fontsize']+1, 
                  loc='upper left', bbox_to_anchor=(1.02, 1))
        ax2.grid(True, alpha=settings['grid_alpha'], linestyle='--', axis='y')
        
        # Adjust layout to make room for full labels
        plt.tight_layout(rect=[0, 0, 0.85, 1])
    
    else:
        ax2.text(0.5, 0.5, 'Insufficient data for grouped bar chart\n(need at least 2 source columns)', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title('Source Profile (Data Not Available)', fontsize=settings['title_fontsize'], fontweight='bold')
    
    plots['2_grouped_bar'] = fig2
    
    # 3. Heatmap "Type vs Metric"
    fig3, ax3 = plt.subplots(figsize=(12, 10))
    
    # Apply scientific paper style
    ax3.set_facecolor('white')
    fig3.patch.set_facecolor('white')
    
    if 'Type' in df.columns and len(df) > 0:
        # Select metrics for heatmap
        heatmap_metrics = ['Analyzed_norm', 'Reference_norm', 'Citing_norm', 'Recent_5_Years']
        available_metrics = [m for m in heatmap_metrics if m in df.columns]
        
        if len(available_metrics) >= 2:
            # Filter out rows with NaN types
            df_valid_types = df[df['Type'].notna()].copy()
            
            if len(df_valid_types) > 0:
                # Group by types and average metrics
                type_metrics = df_valid_types.groupby('Type')[available_metrics].mean().round(4)
                
                # Filter out types with too few entries
                type_counts = df_valid_types.groupby('Type').size()
                valid_types = type_counts[type_counts >= 1].index
                type_metrics = type_metrics.loc[valid_types]
                
                if len(type_metrics) > 0:
                    # Normalization for heatmap
                    heatmap_data = (type_metrics - type_metrics.min()) / (type_metrics.max() - type_metrics.min() + 1e-10)
                    
                    # Use selected colormap
                    cmap = plt.cm.get_cmap(settings.get('cmap', 'YlOrRd'))
                    im = ax3.imshow(heatmap_data, aspect='auto', cmap=cmap)
                    
                    # Set labels
                    ax3.set_xticks(np.arange(len(heatmap_data.columns)))
                    ax3.set_yticks(np.arange(len(heatmap_data.index)))
                    
                    # Use full metric names
                    metric_labels = []
                    for col in heatmap_data.columns:
                        if col == 'Analyzed_norm':
                            metric_labels.append('Analyzed Norm')
                        elif col == 'Reference_norm':
                            metric_labels.append('Reference Norm')
                        elif col == 'Citing_norm':
                            metric_labels.append('Citing Norm')
                        elif col == 'Recent_5_Years':
                            metric_labels.append('Recent 5 Years')
                        else:
                            metric_labels.append(col.replace('_', ' ').title())
                    
                    ax3.set_xticklabels(metric_labels, rotation=45, ha='right', 
                                       fontsize=settings['tick_fontsize'], fontweight='bold')
                    
                    # Use full type names on y-axis
                    y_labels = []
                    for type_name in heatmap_data.index:
                        if isinstance(type_name, str):
                            # Wrap long type names
                            if len(type_name) > 20:
                                y_labels.append(type_name[:17] + '...')
                            else:
                                y_labels.append(type_name)
                        else:
                            y_labels.append(str(type_name))
                    
                    ax3.set_yticklabels(y_labels, fontsize=settings['tick_fontsize'], fontweight='bold')
                    
                    # Add values in cells
                    for i in range(len(heatmap_data.index)):
                        for j in range(len(heatmap_data.columns)):
                            if i < len(type_metrics.index) and j < len(type_metrics.columns):
                                value = type_metrics.iloc[i, j]
                                if not np.isnan(value):
                                    color = 'white' if value > type_metrics.values[~np.isnan(type_metrics.values)].mean() else 'black'
                                    ax3.text(j, i, f'{value:.3f}',
                                            ha='center', va='center', color=color, 
                                            fontsize=settings['tick_fontsize']-1, fontweight='bold')
                    
                    ax3.set_title('Heatmap: Average Metric Values by Term Type', 
                                 fontsize=settings['title_fontsize'], fontweight='bold', pad=20)
                    cbar = plt.colorbar(im, ax=ax3)
                    cbar.ax.tick_params(labelsize=settings['tick_fontsize'])
                    cbar.set_label('Normalized Value', fontsize=settings['label_fontsize'], fontweight='bold')
                else:
                    ax3.text(0.5, 0.5, 'No valid type groups for heatmap', 
                            ha='center', va='center', transform=ax3.transAxes, fontsize=12)
                    ax3.set_title('Heatmap (No Valid Types)', fontsize=settings['title_fontsize'], fontweight='bold')
            else:
                ax3.text(0.5, 0.5, 'No valid Type values for heatmap', 
                        ha='center', va='center', transform=ax3.transAxes, fontsize=12)
                ax3.set_title('Heatmap (No Type Data)', fontsize=settings['title_fontsize'], fontweight='bold')
        else:
            ax3.text(0.5, 0.5, 'Insufficient metrics for heatmap\n(need at least 2 numeric columns)', 
                    ha='center', va='center', transform=ax3.transAxes, fontsize=12)
            ax3.set_title('Heatmap (Insufficient Data)', fontsize=settings['title_fontsize'], fontweight='bold')
    else:
        ax3.text(0.5, 0.5, 'No "Type" column found for heatmap', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Heatmap (Type Data Missing)', fontsize=settings['title_fontsize'], fontweight='bold')
    
    plots['3_heatmap_type'] = fig3
    
    # 4. Scatter plot "Citation Sources"
    fig4, ax4 = plt.subplots(figsize=(12, 8))
    
    # Apply scientific paper style
    ax4.set_facecolor('white')
    fig4.patch.set_facecolor('white')
    ax4.spines['bottom'].set_linewidth(settings['axis_linewidth'])
    ax4.spines['left'].set_linewidth(settings['axis_linewidth'])
    ax4.spines['top'].set_linewidth(settings['axis_linewidth'])
    ax4.spines['right'].set_linewidth(settings['axis_linewidth'])
    ax4.spines['bottom'].set_color('black')
    ax4.spines['left'].set_color('black')
    ax4.spines['top'].set_color('black')
    ax4.spines['right'].set_color('black')
    
    if 'Reference_norm' in top_df.columns and 'Citing_norm' in top_df.columns and len(top_df) > 0:
        # Prepare data
        plot_df = top_df.copy().reset_index(drop=True)
        
        # Calculate sizes safely
        if 'Total_norm' in plot_df.columns:
            plot_df['Size'] = plot_df['Total_norm'] * 500 + 50
        else:
            plot_df['Size'] = 100
        
        # Create color based on Citing/Reference ratio
        colors_scatter = []
        if 'Citing_Reference_Ratio' in plot_df.columns:
            for idx, ratio in plot_df['Citing_Reference_Ratio'].items():
                if pd.isna(ratio):
                    colors_scatter.append('#3498DB')  # Blue for NaN
                elif ratio > 1.5:
                    colors_scatter.append('#E74C3C')  # Red for high citing
                elif ratio > 0.5:
                    colors_scatter.append('#F39C12')  # Orange for medium
                else:
                    colors_scatter.append('#3498DB')  # Blue for low
        else:
            colors_scatter = ['#3498DB'] * len(plot_df)
        
        # Ensure we have valid data
        if len(plot_df) > 0:
            scatter4 = ax4.scatter(
                x=plot_df['Reference_norm'],
                y=plot_df['Citing_norm'],
                s=plot_df['Size'],
                c=colors_scatter,
                alpha=0.7,
                edgecolors='black',
                linewidth=0.5
            )
        
        # Add quadrants if we have data
        if len(plot_df) > 1:
            x_median = plot_df['Reference_norm'].median()
            y_median = plot_df['Citing_norm'].median()
            ax4.axhline(y=y_median, color=settings.get('line_color', 'black'), 
                       linestyle='--', alpha=0.5, linewidth=1)
            ax4.axvline(x=x_median, color=settings.get('line_color', 'black'), 
                       linestyle='--', alpha=0.5, linewidth=1)
            
            # Quadrant labels
            ax4.text(0.05, 0.90, 'Emerging Trends\n(High Citing, Low Ref)', 
                     transform=ax4.transAxes, fontsize=10, fontweight='bold',
                     bbox=dict(boxstyle='round', facecolor='#FFEAA7', alpha=0.8, edgecolor='black'))
            ax4.text(0.65, 0.90, 'Key Topics\n(High Citing, High Ref)', 
                     transform=ax4.transAxes, fontsize=10, fontweight='bold',
                     bbox=dict(boxstyle='round', facecolor='#A3E4D7', alpha=0.8, edgecolor='black'))
            ax4.text(0.05, 0.10, 'Niche Areas\n(Low Citing, Low Ref)', 
                     transform=ax4.transAxes, fontsize=10, fontweight='bold',
                     bbox=dict(boxstyle='round', facecolor='#D5DBDB', alpha=0.8, edgecolor='black'))
            ax4.text(0.65, 0.10, 'Classical Topics\n(Low Citing, High Ref)', 
                     transform=ax4.transAxes, fontsize=10, fontweight='bold',
                     bbox=dict(boxstyle='round', facecolor='#FAD7A0', alpha=0.8, edgecolor='black'))
        
        # Add labels
        if len(plot_df) > 0:
            x_coords = plot_df['Reference_norm'].values
            y_coords = plot_df['Citing_norm'].values
            labels = plot_df['Term'].values if 'Term' in plot_df.columns else [f"Term_{i}" for i in range(len(plot_df))]
            
            add_labels_with_strategy(ax4, x_coords, y_coords, labels, label_strategy, plot_df['Size'].values)
        
        ax4.set_xlabel('Reference Norm (Foundation)', fontsize=settings['label_fontsize'], fontweight='bold')
        ax4.set_ylabel('Citing Norm (Development)', fontsize=settings['label_fontsize'], fontweight='bold')
        ax4.set_title('Citation Analysis: Foundation vs Development', 
                     fontsize=settings['title_fontsize'], fontweight='bold', pad=20)
        ax4.grid(True, alpha=settings['grid_alpha'], linestyle='--')
        
        # Set tick label sizes
        ax4.tick_params(axis='both', which='major', labelsize=settings['tick_fontsize'])
        
        # Add legend for colors if we have ratios
        if 'Citing_Reference_Ratio' in plot_df.columns and len(plot_df) > 0:
            from matplotlib.patches import Patch
            legend_elements = []
            
            # Check if we have such values
            valid_ratios = plot_df['Citing_Reference_Ratio'].dropna()
            if len(valid_ratios) > 0:
                if any(valid_ratios > 1.5):
                    legend_elements.append(Patch(facecolor='#E74C3C', edgecolor='black', label='High Citing/Reference (>1.5)'))
                
                if any((valid_ratios >= 0.5) & (valid_ratios <= 1.5)):
                    legend_elements.append(Patch(facecolor='#F39C12', edgecolor='black', label='Medium (0.5-1.5)'))
                
                if any(valid_ratios < 0.5):
                    legend_elements.append(Patch(facecolor='#3498DB', edgecolor='black', label='Low (<0.5)'))
            
            if legend_elements:
                ax4.legend(handles=legend_elements, title='Citing/Reference Ratio', 
                          fontsize=settings['legend_fontsize'], 
                          title_fontsize=settings['legend_fontsize']+1,
                          loc='upper left', bbox_to_anchor=(1.02, 1))
        
        # Adjust layout to make room for legend
        plt.tight_layout(rect=[0, 0, 0.85, 1])
    else:
        ax4.text(0.5, 0.5, 'Citation data not available\n(need Reference_norm and Citing_norm columns)', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Citation Analysis (Data Not Available)', fontsize=settings['title_fontsize'], fontweight='bold')
    
    plots['4_scatter_citation'] = fig4
    
    # 5. Diagram "Term Lifecycle"
    fig5, ax5 = plt.subplots(figsize=(14, 10))
    
    # Apply scientific paper style
    ax5.set_facecolor('white')
    fig5.patch.set_facecolor('white')
    ax5.spines['bottom'].set_linewidth(settings['axis_linewidth'])
    ax5.spines['left'].set_linewidth(settings['axis_linewidth'])
    ax5.spines['top'].set_linewidth(settings['axis_linewidth'])
    ax5.spines['right'].set_linewidth(settings['axis_linewidth'])
    ax5.spines['bottom'].set_color('black')
    ax5.spines['left'].set_color('black')
    ax5.spines['top'].set_color('black')
    ax5.spines['right'].set_color('black')
    
    if 'First_Year' in top_df.columns and 'Peak_Year' in top_df.columns and len(top_df) > 0:
        # Filter valid years
        plot_df = top_df.copy()
        plot_df = plot_df[plot_df['First_Year'].notna() & plot_df['Peak_Year'].notna()]
        
        if len(plot_df) > 0:
            # Calculate bubble sizes
            if 'Total_norm' in plot_df.columns:
                plot_df['Bubble_Size'] = plot_df['Total_norm'] * 1000 + 100
            else:
                plot_df['Bubble_Size'] = 100
            
            # Create color map based on Recent_5_Years or use Type
            if 'Recent_5_Years' in plot_df.columns:
                recent_vals = plot_df['Recent_5_Years'].dropna()
                if len(recent_vals) > 0:
                    norm = plt.Normalize(recent_vals.min(), recent_vals.max())
                    colors_lifecycle = plt.cm.get_cmap(settings.get('cmap', 'viridis'))(norm(plot_df['Recent_5_Years'].fillna(0)))
                else:
                    colors_lifecycle = ['blue'] * len(plot_df)
            elif 'Type' in plot_df.columns:
                valid_types = plot_df['Type'].dropna()
                if len(valid_types) > 0:
                    type_codes = valid_types.astype('category').cat.codes
                    colors_lifecycle = plt.cm.get_cmap(settings.get('cmap', 'Set2'))(type_codes / max(1, len(valid_types.unique())))
                else:
                    colors_lifecycle = ['blue'] * len(plot_df)
            else:
                colors_lifecycle = ['blue'] * len(plot_df)
            
            if len(plot_df) > 0:
                scatter5 = ax5.scatter(
                    x=plot_df['First_Year'],
                    y=plot_df['Peak_Year'],
                    s=plot_df['Bubble_Size'],
                    c=colors_lifecycle,
                    alpha=0.7,
                    edgecolors='black',
                    linewidth=1
                )
                
                # Add diagonal line
                if len(plot_df) > 0:
                    min_year = min(plot_df['First_Year'].min(), plot_df['Peak_Year'].min())
                    max_year = max(plot_df['First_Year'].max(), plot_df['Peak_Year'].max())
                    ax5.plot([min_year, max_year], [min_year, max_year], 'r--', 
                            alpha=0.5, linewidth=1.5, label='First Year = Peak Year')
                
                # Add labels with full term names
                x_coords = plot_df['First_Year'].values
                y_coords = plot_df['Peak_Year'].values
                labels = plot_df['Term'].values if 'Term' in plot_df.columns else [f"Term_{i}" for i in range(len(plot_df))]
                
                add_labels_with_strategy(ax5, x_coords, y_coords, labels, label_strategy, plot_df['Bubble_Size'].values)
                
                ax5.set_xlabel('First Year (Appearance)', fontsize=settings['label_fontsize'], fontweight='bold')
                ax5.set_ylabel('Peak Year (Maximum Activity)', fontsize=settings['label_fontsize'], fontweight='bold')
                ax5.set_title(f'Term Lifecycle Analysis (Top-{len(plot_df)})', 
                             fontsize=settings['title_fontsize'], fontweight='bold', pad=20)
                ax5.grid(True, alpha=settings['grid_alpha'], linestyle='--')
                ax5.legend(fontsize=settings['legend_fontsize'], loc='upper left')
                
                # Set tick label sizes
                ax5.tick_params(axis='both', which='major', labelsize=settings['tick_fontsize'])
                
                # Add colorbar if using Recent_5_Years
                if 'Recent_5_Years' in plot_df.columns:
                    recent_vals = plot_df['Recent_5_Years'].dropna()
                    if len(recent_vals) > 0:
                        norm = plt.Normalize(recent_vals.min(), recent_vals.max())
                        sm = plt.cm.ScalarMappable(cmap=plt.cm.get_cmap(settings.get('cmap', 'viridis')), norm=norm)
                        sm.set_array([])
                        cbar = plt.colorbar(sm, ax=ax5)
                        cbar.ax.tick_params(labelsize=settings['tick_fontsize'])
                        cbar.set_label('Recent 5 Years Count', fontsize=settings['label_fontsize'], fontweight='bold')
                
                # Add size legend
                sizes_example = [100, 500, 1000]
                labels_example = ['Small', 'Medium', 'Large Total Norm']
                for size, label in zip(sizes_example, labels_example):
                    ax5.scatter([], [], s=size, c='gray', alpha=0.5, edgecolors='black', 
                               linewidth=1, label=label)
            else:
                ax5.text(0.5, 0.5, 'No valid year data for lifecycle plot', 
                        ha='center', va='center', transform=ax5.transAxes, fontsize=12)
                ax5.set_title('Term Lifecycle (No Valid Data)', fontsize=settings['title_fontsize'], fontweight='bold')
        else:
            ax5.text(0.5, 0.5, 'No valid First_Year and Peak_Year data', 
                    ha='center', va='center', transform=ax5.transAxes, fontsize=12)
            ax5.set_title('Term Lifecycle (Data Missing)', fontsize=settings['title_fontsize'], fontweight='bold')
    else:
        ax5.text(0.5, 0.5, 'Lifecycle data not available\n(need First_Year and Peak_Year columns)', 
                ha='center', va='center', transform=ax5.transAxes, fontsize=12)
        ax5.set_title('Term Lifecycle (Data Not Available)', fontsize=settings['title_fontsize'], fontweight='bold')
    
    plots['5_lifecycle'] = fig5
    
    # 6. Normalized stacked bar chart
    fig6, ax6 = plt.subplots(figsize=(16, 10))
    
    # Apply scientific paper style
    ax6.set_facecolor('white')
    fig6.patch.set_facecolor('white')
    ax6.spines['bottom'].set_linewidth(settings['axis_linewidth'])
    ax6.spines['left'].set_linewidth(settings['axis_linewidth'])
    ax6.spines['top'].set_linewidth(settings['axis_linewidth'])
    ax6.spines['right'].set_linewidth(settings['axis_linewidth'])
    ax6.spines['bottom'].set_color('black')
    ax6.spines['left'].set_color('black')
    ax6.spines['top'].set_color('black')
    ax6.spines['right'].set_color('black')
    
    # Calculate percentage distribution
    source_columns = ['Analyzed_norm', 'Reference_norm', 'Citing_norm']
    available_source_cols = [col for col in source_columns if col in top_df.columns]
    
    if len(available_source_cols) >= 2 and len(top_df) > 0:
        # Filter valid data
        valid_data = top_df[available_source_cols].copy()
        valid_data = valid_data.dropna()
        
        if len(valid_data) > 0:
            top_df_norm = valid_data.copy()
            top_df_norm = top_df_norm.div(top_df_norm.sum(axis=1) + 1e-10, axis=0) * 100
            
            x = np.arange(len(top_df_norm))
            bottom = np.zeros(len(top_df_norm))
            
            colors = ['#E74C3C', '#3498DB', '#2ECC71']
            for i, col in enumerate(available_source_cols):
                if col in top_df_norm.columns:
                    bars = ax6.bar(x, top_df_norm[col], bottom=bottom, 
                                  label=col.split('_')[0], 
                                  color=colors[i % len(colors)], alpha=0.8, edgecolor='black')
                    bottom += top_df_norm[col]
            
            ax6.set_xlabel('Terms', fontsize=settings['label_fontsize'], fontweight='bold')
            ax6.set_ylabel('Percentage Distribution (%)', fontsize=settings['label_fontsize'], fontweight='bold')
            ax6.set_title(f'Normalized Source Distribution (Top-{len(top_df_norm)})', 
                         fontsize=settings['title_fontsize'], fontweight='bold', pad=20)
            ax6.set_xticks(x)
            
            # Set tick label sizes
            ax6.tick_params(axis='both', which='major', labelsize=settings['tick_fontsize'])
            
            # Use full term names with word wrapping
            x_labels = []
            for idx in range(len(top_df_norm)):
                if idx < len(top_df):
                    term = top_df.iloc[idx]['Term'] if 'Term' in top_df.columns else f"Term_{idx}"
                    if isinstance(term, str):
                        # Wrap long term names
                        words = str(term).split()
                        wrapped_label = ''
                        current_line = ''
                        for word in words:
                            if len(current_line + ' ' + word) <= 20:
                                current_line += ' ' + word if current_line else word
                            else:
                                wrapped_label += current_line + '\n'
                                current_line = word
                        wrapped_label += current_line
                        x_labels.append(wrapped_label)
                    else:
                        x_labels.append(str(term))
            
            if len(x_labels) == len(x):
                ax6.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=settings['tick_fontsize']-1)
            
            # Move legend outside the plot area
            ax6.legend(title='Source Type', fontsize=settings['legend_fontsize'], 
                      title_fontsize=settings['legend_fontsize']+1,
                      loc='upper left', bbox_to_anchor=(1.02, 1))
            ax6.grid(True, alpha=settings['grid_alpha'], linestyle='--', axis='y')
            
            # Add percentage labels for large segments
            for i in range(len(top_df_norm)):
                total_height = 0
                for j, col in enumerate(available_source_cols):
                    if col in top_df_norm.columns and i < len(top_df_norm):
                        height = top_df_norm.iloc[i, top_df_norm.columns.get_loc(col)]
                        if height > 10:  # Only label segments > 10%
                            ax6.text(i, total_height + height/2, f'{height:.0f}%',
                                    ha='center', va='center', fontsize=settings['tick_fontsize']-2, 
                                    fontweight='bold', color='white' if height > 30 else 'black')
                        total_height += height
        else:
            ax6.text(0.5, 0.5, 'No valid source data for stacked chart', 
                    ha='center', va='center', transform=ax6.transAxes, fontsize=12)
            ax6.set_title('Normalized Source Distribution (No Valid Data)', fontsize=settings['title_fontsize'], fontweight='bold')
    else:
        ax6.text(0.5, 0.5, 'Insufficient source data for stacked chart', 
                ha='center', va='center', transform=ax6.transAxes, fontsize=12)
        ax6.set_title('Normalized Source Distribution (Data Not Available)', fontsize=settings['title_fontsize'], fontweight='bold')
    
    # Adjust layout to make room for legend
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    plots['6_stacked_percentage'] = fig6
    
    # 7. Correlation matrix
    fig7, ax7 = plt.subplots(figsize=(12, 10))
    
    # Apply scientific paper style
    ax7.set_facecolor('white')
    fig7.patch.set_facecolor('white')
    
    numeric_cols = ['Analyzed_count', 'Reference_count', 'Citing_count',
                   'Analyzed_norm', 'Reference_norm', 'Citing_norm',
                   'Total_norm', 'First_Year', 'Peak_Year', 'Recent_5_Years',
                   'Age', 'Activity_Rate', 'Citing_Reference_Ratio']
    numeric_cols = [col for col in numeric_cols if col in df.columns]
    
    if len(numeric_cols) > 1:
        # Get numeric data
        numeric_data = df[numeric_cols].copy()
        numeric_data = numeric_data.dropna()
        
        if len(numeric_data) > 1:
            corr_matrix = numeric_data.corr()
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            
            # Use selected colormap
            cmap = plt.cm.get_cmap(settings.get('cmap', 'RdBu_r'))
            sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                       cmap=cmap, center=0, ax=ax7,
                       square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                       annot_kws={"size": settings['tick_fontsize']-1, "weight": "bold"})
            
            # Improve label readability with full names
            x_labels = []
            for label in ax7.get_xticklabels():
                text = label.get_text()
                if text == 'Analyzed_count':
                    x_labels.append('Analyzed Count')
                elif text == 'Reference_count':
                    x_labels.append('Reference Count')
                elif text == 'Citing_count':
                    x_labels.append('Citing Count')
                elif text == 'Analyzed_norm':
                    x_labels.append('Analyzed Norm')
                elif text == 'Reference_norm':
                    x_labels.append('Reference Norm')
                elif text == 'Citing_norm':
                    x_labels.append('Citing Norm')
                elif text == 'Total_norm':
                    x_labels.append('Total Norm')
                elif text == 'First_Year':
                    x_labels.append('First Year')
                elif text == 'Peak_Year':
                    x_labels.append('Peak Year')
                elif text == 'Recent_5_Years':
                    x_labels.append('Recent 5 Years')
                elif text == 'Age':
                    x_labels.append('Age')
                elif text == 'Activity_Rate':
                    x_labels.append('Activity Rate')
                elif text == 'Citing_Reference_Ratio':
                    x_labels.append('Citing/Ref Ratio')
                else:
                    x_labels.append(text.replace('_', ' ').title())
            
            ax7.set_xticklabels(x_labels, rotation=45, ha='right', 
                               fontsize=settings['tick_fontsize'], fontweight='bold')
            ax7.set_yticklabels(x_labels, rotation=0, 
                               fontsize=settings['tick_fontsize'], fontweight='bold')
            
            ax7.set_title('Correlation Matrix of Numerical Features', 
                         fontsize=settings['title_fontsize'], fontweight='bold', pad=20)
        else:
            ax7.text(0.5, 0.5, 'Insufficient numeric data for correlation matrix', 
                    ha='center', va='center', transform=ax7.transAxes, fontsize=12)
            ax7.set_title('Correlation Matrix (Insufficient Data)', fontsize=settings['title_fontsize'], fontweight='bold')
    else:
        ax7.text(0.5, 0.5, 'Need at least 2 numeric columns for correlation matrix', 
                ha='center', va='center', transform=ax7.transAxes, fontsize=12)
        ax7.set_title('Correlation Matrix (Insufficient Data)', fontsize=settings['title_fontsize'], fontweight='bold')
    
    plots['7_correlation_matrix'] = fig7
    
    plt.close('all')  # Close all figures
    return plots

def create_download_zip(plots_dict, df, report):
    """Create ZIP archive with all plots and data"""
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Save plots
        for name, fig in plots_dict.items():
            img_buffer = io.BytesIO()
            fig.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='black')
            img_buffer.seek(0)
            zip_file.writestr(f'plots/{name}.png', img_buffer.read())
        
        # Save processed data
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        zip_file.writestr('processed_data.csv', csv_buffer.getvalue())
        
        # Save report
        zip_file.writestr('analysis_report.txt', report)
        
        # Save README
        readme = """TERM ANALYSIS - RESULTS
====================================

Archive Contents:
1. plots/ - directory with plots
2. processed_data.csv - processed data with calculated columns
3. analysis_report.txt - text report with insights

All plots are in scientific style with white background, appropriate font, and black borders.
All term names are displayed in full (no truncation) with word wrapping where needed.
Legends are positioned to avoid overlap with plot elements.
"""
        zip_file.writestr('README.txt', readme)
    
    zip_buffer.seek(0)
    return zip_buffer

def get_plot_settings(plot_type):
    """Get plot-specific settings from session state"""
    if 'plot_settings' not in st.session_state:
        st.session_state['plot_settings'] = {}
    
    plot_key = f"{plot_type}_settings"
    if plot_key not in st.session_state['plot_settings']:
        # Default settings for each plot
        st.session_state['plot_settings'][plot_key] = {
            'title_fontsize': 14,
            'label_fontsize': 12,
            'tick_fontsize': 10,
            'legend_fontsize': 9,
            'cmap': 'viridis',
            'scatter_color': '#0000FF',
            'line_color': '#000000',
            'grid_alpha': 0.3,
            'axis_linewidth': 1.5,
            'top_n': 20
        }
    
    return st.session_state['plot_settings'][plot_key]

def update_plot_settings(plot_type, key, value):
    """Update plot settings in session state"""
    if 'plot_settings' not in st.session_state:
        st.session_state['plot_settings'] = {}
    
    plot_key = f"{plot_type}_settings"
    if plot_key not in st.session_state['plot_settings']:
        st.session_state['plot_settings'][plot_key] = {}
    
    st.session_state['plot_settings'][plot_key][key] = value

def main():
    """Main Streamlit app"""
    
    # Initialize session state
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'analyze' not in st.session_state:
        st.session_state.analyze = False
    if 'plot_settings' not in st.session_state:
        st.session_state.plot_settings = {}
    
    # Sidebar for input controls
    with st.sidebar:
        st.header("📝 Data Input")
        
        # Data loading method
        upload_method = st.radio(
            "Select data loading method:",
            ['Paste CSV/TSV data', 'Upload CSV file', 'Use example data'],
            index=0
        )
        
        df = None
        
        if upload_method == 'Paste CSV/TSV data':
            data_text = st.text_area(
                "Paste data here (with headers)\nSeparator: tab or comma",
                height=200,
                help="Paste your CSV or TSV data with headers"
            )
            
            if st.button("📊 Parse Data", type="primary", key="parse_data"):
                if data_text.strip():
                    with st.spinner("Parsing data..."):
                        df = parse_data(data_text)
                        if df is not None:
                            st.session_state.df = df
                            st.session_state.analyze = False
                            st.rerun()
                else:
                    st.error("Please paste data in the text field")
        
        elif upload_method == 'Upload CSV file':
            uploaded_file = st.file_uploader(
                "Select CSV/TSV file",
                type=['csv', 'tsv', 'txt'],
                help="Upload a CSV or TSV file with your data"
            )
            
            if st.button("📊 Parse Data", type="primary", key="parse_upload"):
                if uploaded_file is not None:
                    with st.spinner("Parsing data..."):
                        df = parse_data(None, uploaded_file)
                        if df is not None:
                            st.session_state.df = df
                            st.session_state.analyze = False
                            st.rerun()
                else:
                    st.error("Please upload a file first")
        
        elif upload_method == 'Use example data':
            if st.button("📊 Load Example Data", type="primary", key="parse_example"):
                with st.spinner("Loading example data..."):
                    example_data = """Term	Type	Analyzed count	Reference count	Citing Count	Analyzed norm count	Reference norm count	Citing norm Count	Total norm count	First_Year	Peak_Year	Recent_5_Years_Count
Electrochemical cell	Concept	2	22	4	0.2	0.0058	0.0051	0.2109	2008	2025	10
High-temperature electrolysis	Concept	1	340	16	0.1	0.0892	0.0205	0.2097	2003	2019	83
Renewable energy	Field	2	23	2	0.2	0.006	0.0026	0.2086	2008	2018	14
Oxide	Domain	1	222	31	0.1	0.0582	0.0397	0.1979	2002	2018	80
Cathode	Concept	0	578	33	0	0.1516	0.0423	0.1938	1994	2019	141
Materials science	Subfield	0	510	45	0	0.1338	0.0576	0.1914	1963	2019	162
Programming language	Concept	1	244	18	0.1	0.064	0.023	0.187	1978	2019	75
Mathematics	Concept	1	174	31	0.1	0.0456	0.0397	0.1853	1981	2025	79
Chromatography	Concept	0	611	19	0	0.1602	0.0243	0.1846	1975	2002	99
Optics	Concept	1	254	12	0.1	0.0666	0.0154	0.182	1978	2002	48
Polymer electrolyte membrane electrolysis	Concept	1	239	8	0.1	0.0627	0.0102	0.1729	1988	2022	57"""
                    df = parse_data(example_data)
                    if df is not None:
                        st.session_state.df = df
                        st.session_state.analyze = False
                        st.rerun()
        
        st.markdown("---")
        
        # Analysis parameters - only show if data is loaded
        if st.session_state.df is not None:
            st.header("⚙️ General Analysis Parameters")
            
            # Global parameters
            label_strategy = st.selectbox(
                "Label placement strategy:",
                ['smart', 'all', 'top', 'manual'],
                index=0,
                help="Choose how to place labels on plots to avoid overlap",
                key="global_label_strategy"
            )
            
            # Store global settings in session state
            st.session_state.label_strategy = label_strategy
            
            st.markdown("---")
            
            # Analysis button
            if st.button("🔍 Analyze Data", type="primary", use_container_width=True, key="analyze_data"):
                st.session_state.analyze = True
                st.rerun()
    
    # Main content area
    if st.session_state.df is not None and st.session_state.analyze:
        df = st.session_state.df
        
        st.header("📊 Analysis Results")
        
        # Create report
        with st.spinner("Generating report..."):
            # Use default top_n for report
            report = create_insights_report(df, 20)
        
        # Display report in expandable section
        with st.expander("📋 Analysis Report", expanded=True):
            st.text(report)
        
        st.header("📈 Visualization Plots")
        
        # Define available plots
        plot_types = [
            "1_bubble_plot",
            "2_grouped_bar", 
            "3_heatmap_type",
            "4_scatter_citation",
            "5_lifecycle",
            "6_stacked_percentage",
            "7_correlation_matrix"
        ]
        
        plot_names = [
            "Bubble Plot: Significance vs Recency",
            "Grouped Bar: Source Profile",
            "Heatmap: Type vs Metric",
            "Scatter: Citation Analysis",
            "Lifecycle Analysis",
            "Stacked Bar: Source Distribution",
            "Correlation Matrix"
        ]
        
        # Create tabs for each plot
        tabs = st.tabs(plot_names)
        
        all_plots = {}
        
        for i, (tab, plot_type, plot_name) in enumerate(zip(tabs, plot_types, plot_names)):
            with tab:
                col1, col2 = st.columns([3, 1])
                
                with col2:
                    st.subheader(f"Settings for {plot_name}")
                    
                    # Get current settings
                    current_settings = get_plot_settings(plot_type)
                    
                    # Plot-specific settings
                    with st.expander("📏 Font Sizes", expanded=False):
                        title_fontsize = st.slider(
                            "Title font size",
                            min_value=8,
                            max_value=24,
                            value=current_settings.get('title_fontsize', 14),
                            step=1,
                            key=f"{plot_type}_title_fontsize"
                        )
                        update_plot_settings(plot_type, 'title_fontsize', title_fontsize)
                        
                        label_fontsize = st.slider(
                            "Axis label font size",
                            min_value=8,
                            max_value=20,
                            value=current_settings.get('label_fontsize', 12),
                            step=1,
                            key=f"{plot_type}_label_fontsize"
                        )
                        update_plot_settings(plot_type, 'label_fontsize', label_fontsize)
                        
                        tick_fontsize = st.slider(
                            "Tick label font size",
                            min_value=6,
                            max_value=16,
                            value=current_settings.get('tick_fontsize', 10),
                            step=1,
                            key=f"{plot_type}_tick_fontsize"
                        )
                        update_plot_settings(plot_type, 'tick_fontsize', tick_fontsize)
                        
                        legend_fontsize = st.slider(
                            "Legend font size",
                            min_value=6,
                            max_value=16,
                            value=current_settings.get('legend_fontsize', 9),
                            step=1,
                            key=f"{plot_type}_legend_fontsize"
                        )
                        update_plot_settings(plot_type, 'legend_fontsize', legend_fontsize)
                    
                    with st.expander("🎨 Colors", expanded=False):
                        # Colormap selection
                        cmap_options = ['viridis', 'plasma', 'inferno', 'magma', 'cividis',
                                       'coolwarm', 'RdBu_r', 'Set2', 'Set3', 'tab20c',
                                       'YlOrRd', 'YlOrBr', 'PuBu', 'Greens', 'Blues']
                        cmap = st.selectbox(
                            "Color map",
                            cmap_options,
                            index=cmap_options.index(current_settings.get('cmap', 'viridis')),
                            key=f"{plot_type}_cmap"
                        )
                        update_plot_settings(plot_type, 'cmap', cmap)
                        
                        # For scatter plots
                        if 'scatter' in plot_type or 'bubble' in plot_type:
                            scatter_color = st.color_picker(
                                "Scatter color",
                                value=current_settings.get('scatter_color', '#0000FF'),
                                key=f"{plot_type}_scatter_color"
                            )
                            update_plot_settings(plot_type, 'scatter_color', scatter_color)
                        
                        # Line color
                        line_color = st.color_picker(
                            "Line color",
                            value=current_settings.get('line_color', '#000000'),
                            key=f"{plot_type}_line_color"
                        )
                        update_plot_settings(plot_type, 'line_color', line_color)
                    
                    with st.expander("⚙️ Other Settings", expanded=False):
                        grid_alpha = st.slider(
                            "Grid transparency",
                            min_value=0.0,
                            max_value=1.0,
                            value=current_settings.get('grid_alpha', 0.3),
                            step=0.05,
                            key=f"{plot_type}_grid_alpha"
                        )
                        update_plot_settings(plot_type, 'grid_alpha', grid_alpha)
                        
                        axis_linewidth = st.slider(
                            "Axis line width",
                            min_value=0.5,
                            max_value=3.0,
                            value=current_settings.get('axis_linewidth', 1.5),
                            step=0.1,
                            key=f"{plot_type}_axis_linewidth"
                        )
                        update_plot_settings(plot_type, 'axis_linewidth', axis_linewidth)
                        
                        # Number of terms for this specific plot
                        max_terms = min(100, len(df))
                        top_n = st.slider(
                            "Number of terms to show",
                            min_value=5,
                            max_value=max_terms,
                            value=current_settings.get('top_n', min(20, max_terms)),
                            step=5,
                            key=f"{plot_type}_top_n"
                        )
                        update_plot_settings(plot_type, 'top_n', top_n)
                    
                    # Regenerate plot button
                    if st.button(f"🔄 Update {plot_name.split(':')[0]}", key=f"update_{plot_type}"):
                        st.rerun()
                
                with col1:
                    # Create the specific plot with its settings
                    with st.spinner(f"Creating {plot_name}..."):
                        # Get settings for this plot
                        plot_settings = get_plot_settings(plot_type)
                        
                        # Create single plot
                        if plot_type == "1_bubble_plot":
                            plots = create_all_plots(
                                df, 
                                top_n=plot_settings['top_n'],
                                label_strategy=st.session_state.get('label_strategy', 'smart'),
                                plot_settings=plot_settings
                            )
                            if plot_type in plots:
                                all_plots[plot_type] = plots[plot_type]
                                st.pyplot(plots[plot_type])
                        
                        elif plot_type == "2_grouped_bar":
                            plots = create_all_plots(
                                df,
                                top_n=plot_settings['top_n'],
                                label_strategy=st.session_state.get('label_strategy', 'smart'),
                                plot_settings=plot_settings
                            )
                            if plot_type in plots:
                                all_plots[plot_type] = plots[plot_type]
                                st.pyplot(plots[plot_type])
                        
                        elif plot_type == "3_heatmap_type":
                            plots = create_all_plots(
                                df,
                                top_n=plot_settings['top_n'],
                                label_strategy=st.session_state.get('label_strategy', 'smart'),
                                plot_settings=plot_settings
                            )
                            if plot_type in plots:
                                all_plots[plot_type] = plots[plot_type]
                                st.pyplot(plots[plot_type])
                        
                        elif plot_type == "4_scatter_citation":
                            plots = create_all_plots(
                                df,
                                top_n=plot_settings['top_n'],
                                label_strategy=st.session_state.get('label_strategy', 'smart'),
                                plot_settings=plot_settings
                            )
                            if plot_type in plots:
                                all_plots[plot_type] = plots[plot_type]
                                st.pyplot(plots[plot_type])
                        
                        elif plot_type == "5_lifecycle":
                            plots = create_all_plots(
                                df,
                                top_n=plot_settings['top_n'],
                                label_strategy=st.session_state.get('label_strategy', 'smart'),
                                plot_settings=plot_settings
                            )
                            if plot_type in plots:
                                all_plots[plot_type] = plots[plot_type]
                                st.pyplot(plots[plot_type])
                        
                        elif plot_type == "6_stacked_percentage":
                            plots = create_all_plots(
                                df,
                                top_n=plot_settings['top_n'],
                                label_strategy=st.session_state.get('label_strategy', 'smart'),
                                plot_settings=plot_settings
                            )
                            if plot_type in plots:
                                all_plots[plot_type] = plots[plot_type]
                                st.pyplot(plots[plot_type])
                        
                        elif plot_type == "7_correlation_matrix":
                            plots = create_all_plots(
                                df,
                                top_n=plot_settings['top_n'],
                                label_strategy=st.session_state.get('label_strategy', 'smart'),
                                plot_settings=plot_settings
                            )
                            if plot_type in plots:
                                all_plots[plot_type] = plots[plot_type]
                                st.pyplot(plots[plot_type])
        
        # Download button
        if all_plots:
            st.header("💾 Download Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📥 Download All Plots (ZIP)", type="secondary"):
                    with st.spinner("Creating ZIP archive..."):
                        zip_buffer = create_download_zip(all_plots, df, report)
                        
                        # Create download link
                        b64 = base64.b64encode(zip_buffer.getvalue()).decode()
                        filename = f"term_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.zip"
                        
                        href = f'<a href="data:application/zip;base64,{b64}" download="{filename}">⬇️ Download ZIP Archive</a>'
                        st.markdown(href, unsafe_allow_html=True)
            
            with col2:
                # Download processed data
                csv = df.to_csv(index=False)
                b64_csv = base64.b64encode(csv.encode()).decode()
                href_csv = f'<a href="data:file/csv;base64,{b64_csv}" download="processed_data.csv">📄 Download Processed Data (CSV)</a>'
                st.markdown(href_csv, unsafe_allow_html=True)
    
    else:
        # Welcome screen
        st.header("Welcome to Interactive Term Analyzer")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("""
            **📊 Data Analysis**
            - Parse CSV/TSV data
            - Automatic column detection
            - Data cleaning and validation
            """)
        
        with col2:
            st.info("""
            **📈 Visualization**
            - 7 different plot types
            - Scientific styling with white background
            - Black borders for all plots
            - Customizable font sizes and colors
            """)
        
        with col3:
            st.info("""
            **⚙️ Customization**
            - Individual settings for each plot
            - Adjust font sizes, colors, line widths
            - Control number of terms per plot
            - Smart label placement
            """)
        
        st.markdown("---")
        
        st.subheader("📋 Instructions:")
        st.markdown("""
        1. **Select data loading method** in the sidebar
        2. **Paste data** or **upload file** with your term analysis data
        3. **Click 'Parse Data'** to load the data
        4. **Configure general parameters** (label placement strategy)
        5. **Click 'Analyze Data'** to generate visualizations
        6. **Explore plots** in the interactive tabs
        7. **Customize each plot** individually using the settings panel
        8. **Download results** as a ZIP archive
        
        **🎨 Scientific Paper Style:** All plots have white background, black borders, and clear readable fonts
        **⚙️ Per-Plot Settings:** Each plot can be customized independently
        """)
        
        # Example data preview
        with st.expander("📋 Example Data Format"):
            st.markdown("""
            Your data should include at minimum:
            - **Term**: The term name
            - **Type**: Category/type of term
            - **Total_norm**: Normalized total count
            
            Optional but recommended columns:
            - Analyzed_count, Reference_count, Citing_count
            - Analyzed_norm, Reference_norm, Citing_norm
            - First_Year, Peak_Year, Recent_5_Years
            """)
            
            example_df = pd.DataFrame({
                'Term': ['Electrochemical cell', 'High-temperature electrolysis'],
                'Type': ['Concept', 'Concept'],
                'Analyzed_count': [2, 1],
                'Reference_count': [22, 340],
                'Citing_count': [4, 16],
                'Analyzed_norm': [0.2, 0.1],
                'Reference_norm': [0.0058, 0.0892],
                'Citing_norm': [0.0051, 0.0205],
                'Total_norm': [0.2109, 0.2097],
                'First_Year': [2008, 2003],
                'Peak_Year': [2025, 2019],
                'Recent_5_Years': [10, 83]
            })
            
            st.dataframe(example_df, use_container_width=True)

if __name__ == "__main__":
    main()

