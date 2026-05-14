import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def main():
    # Load targets
    class_info = pd.read_csv('data/class.tsv', header=None, names=['Estrogen_Receptor'])
    
    # Load features metadata
    metadata_df = pd.read_csv('data/columns.tsv', sep='\t', comment='#')
    metadata_df['GeneSymbol'] = metadata_df['GeneSymbol'].astype(str).str.strip()
    
    # Load expression matrix
    data_df = pd.read_csv('data/filtered.tsv', sep='\t')
    data_df.columns = data_df.columns.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)

    # Find identifiers for target genes
    xbp1_ident = metadata_df.loc[metadata_df['GeneSymbol'] == 'XBP1', 'ID'].values[0]
    gata3_ident = metadata_df.loc[metadata_df['GeneSymbol'] == 'GATA3', 'ID'].values[0]

    # Convert to string to match columns
    col_x = str(int(xbp1_ident)).strip()
    col_g = str(int(gata3_ident)).strip()

    # Extract relevant columns
    feat_matrix = data_df[[col_g, col_x]]

    # Boolean indexing for statuses
    is_neg = (class_info['Estrogen_Receptor'] == 0)
    is_pos = (class_info['Estrogen_Receptor'] == 1)

    # First Plot: Basic Scatter
    plt.figure(figsize=(6, 5))
    plt.scatter(feat_matrix[is_neg][col_g], feat_matrix[is_neg][col_x], c='black', label='Negative (0)', s=15)
    plt.scatter(feat_matrix[is_pos][col_g], feat_matrix[is_pos][col_x], c='red', label='Positive (1)', s=15)
    plt.xlabel('Expression: GATA3')
    plt.ylabel('Expression: XBP1')
    plt.title('Gene Correlation Scatter')
    plt.legend()
    
    path_scatter = os.path.join(os.getcwd(), 'gene_scatter.png')
    plt.savefig(path_scatter, dpi=300, bbox_inches='tight')
    print(f"Generated output: {path_scatter}")
    plt.close()

    # PCA Calculation
    pca_analyzer = PCA(n_components=2)
    pca_analyzer.fit(feat_matrix)

    # Second Plot: PCA Vectors
    plt.figure(figsize=(6, 5))
    plt.scatter(feat_matrix[is_neg][col_g], feat_matrix[is_neg][col_x], c='black', s=15)
    plt.scatter(feat_matrix[is_pos][col_g], feat_matrix[is_pos][col_x], c='red', s=15)

    g_mean, x_mean = feat_matrix.mean()
    for var, vec in zip(pca_analyzer.explained_variance_, pca_analyzer.components_):
        scaled_vec = vec * 2 * np.sqrt(var)
        plt.annotate('', xy=(g_mean + scaled_vec[0], x_mean + scaled_vec[1]), 
                     xytext=(g_mean, x_mean),
                     arrowprops=dict(arrowstyle="->", linewidth=1.5))

    plt.xlabel('Expression: GATA3')
    plt.ylabel('Expression: XBP1')
    plt.title('Principal Components Overlay')

    path_pca_axes = os.path.join(os.getcwd(), 'pca_vectors.png')
    plt.savefig(path_pca_axes, dpi=300, bbox_inches='tight')
    print(f"Generated output: {path_pca_axes}")
    plt.close()

    # Third Plot: 1D Projection
    proj_pc1 = pca_analyzer.transform(feat_matrix)[:, 0]

    plt.figure(figsize=(6, 3))
    plt.scatter(proj_pc1[is_neg], np.zeros(sum(is_neg)), c='black', s=15)
    plt.scatter(proj_pc1[is_pos], np.ones(sum(is_pos)), c='red', s=15)
    plt.xlabel('1D Projection (PC1)')
    plt.yticks([0, 1], ['Negative', 'Positive'])
    plt.ylim(-0.5, 1.5)
    plt.title('Data Projection onto PC1')

    path_proj = os.path.join(os.getcwd(), 'pc1_proj.png')
    plt.savefig(path_proj, dpi=300, bbox_inches='tight')
    print(f"Generated output: {path_proj}")
    plt.close()

if __name__ == '__main__':
    main()
