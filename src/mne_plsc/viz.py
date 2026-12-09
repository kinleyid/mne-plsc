
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import gridspec, cm, colors, patches, ticker

from . import utils

from pdb import set_trace

def _get_ax(ax=None):
    if ax is None:
        f, ax = plt.subplots(layout='constrained')
    else:
        f = ax.figure
    return f, ax

def _subdivide_ax(ax, nrows=1, ncols=1, sharex=False, sharey=False):
    gs = gridspec.GridSpecFromSubplotSpec(nrows=nrows,
                                          ncols=ncols,
                                          subplot_spec=ax.get_subplotspec())
    f = ax.figure
    ax.remove()
    ax0 = f.add_subplot(gs[0])
    if sharex:
        sharex = ax0
    else:
        sharex = None
    if sharey:
        sharey = ax0
    else:
        sharey = None
    axes = [f.add_subplot(gs[i],
                          sharex=ax0,
                          sharey=ax0)
            for i in range(1, nrows*ncols)]
    ax = np.stack([ax0] + axes)
    ax = ax.reshape((nrows, ncols))
    return ax

def score_scatterplot(df, grouping, ax=None):
    f, ax = _get_ax(ax)
    if grouping == 'both':
        ax = _subdivide_ax(ax,
                           ncols=df['between'].nunique(),
                           sharex=True,
                           sharey=True)
        for ax_idx, (group_name, sub_df) in enumerate(df.groupby('between')):
            curr_ax = ax[0, ax_idx]
            col = sub_df['within'].cat.codes.map(cm.tab10)
            sub_df.plot.scatter(x='design_score',
                                y='data_score',
                                c=col,
                                ax=curr_ax)
            curr_ax.set_title(group_name)
            if ax_idx == 0:
                # Add legend manually
                handles = [
                    patches.Patch(color=cm.tab10(code), label=cat)
                    for code, cat in enumerate(sub_df['within'].cat.categories)
                ]
                curr_ax.legend(handles=handles)
            curr_ax.set_xlabel(None)
            curr_ax.set_ylabel(None)
        f.supxlabel('Design score')
        f.supylabel('Brain score')
    elif grouping == 'neither':
        df.plot.scatter(x='design_score',
                        y='data_score',
                        xlabel='Design score',
                        ylabel='Brain score',
                        ax=ax)
    else:
        col = df[grouping].cat.codes.map(cm.tab10)
        df.plot.scatter(x='design_score',
                        y='data_score',
                        c=col,
                        xlabel='Design score',
                        ylabel='Brain score',
                        ax=ax)
        # Add legend manually
        handles = [
            patches.Patch(color=cm.tab10(code), label=cat)
            for code, cat in enumerate(df[grouping].cat.categories)
        ]
        ax.legend(handles=handles)
    return f, ax

def boot_stat_barplot(df, boot_stat, grouping, with_ci=False, ax=None):
    f, ax = _get_ax(ax)

    def _compute_yerr(pivoted_stat, pivoted_l, pivoted_u):
        if not with_ci:
            return None
        return {col: np.array([pivoted_stat[col] - pivoted_l[col],
                               pivoted_u[col] - pivoted_stat[col]])
                for col in pivoted_stat.columns}

    def _pivot_and_plot(sub_df, index, columns, ax):
        pivot_values = ['stat'] + (['L_CI', 'U_CI'] if with_ci else [])
        if index is None:
            pivoted = sub_df.pivot(columns=columns, values=pivot_values)
        else:
            pivoted = sub_df.pivot(index=index, columns=columns, values=pivot_values)
        yerr = _compute_yerr(pivoted['stat'], pivoted.get('L_CI', {}), pivoted.get('U_CI', {})) if with_ci else None
        pivoted['stat'].plot.bar(yerr=yerr, ax=ax)
        ax.axhline(y=0, c='k')
        ax.set_xlabel(None)
        return ax

    if boot_stat == 'score-covariate-corr':
        if grouping == 'both':
            groups = list(df.groupby('between'))
            ax = _subdivide_ax(ax, nrows=len(groups))
            for ax_idx, (group, sub_df) in enumerate(groups):
                curr_ax = ax[ax_idx, 0]
                curr_ax.set_title(group)
                _pivot_and_plot(sub_df, index='within', columns='covariate', ax=curr_ax)
                legend = curr_ax.get_legend()
                # Show legend only for first axis
                if ax_idx == 0:
                    legend.set_title(None)
                else:
                    legend.remove()
                # Show x ticks only for last axis
                if ax_idx < (len(groups) - 1):
                    curr_ax.tick_params(axis='x',
                                        bottom=False,
                                        labelbottom=False)
                curr_ax.set_ylabel('Correlation with brain score')
        else:
            if grouping == 'neither':
                pivot_index = None
            else:
                pivot_index = grouping
            ax = _pivot_and_plot(df, index=pivot_index, columns='covariate', ax=ax)
            ax.get_legend().set_title(None)
            # x ticks are not meaningful
            '''
            ax.tick_params(axis='x',
                           bottom=False,
                           labelbottom=False)
            '''
            ax.set_ylabel('Correlation with brain score')
    elif boot_stat in ['condwise-scores', 'condwise-scores-centred']:
        if grouping == 'both':
            ax = _pivot_and_plot(df, index='between', columns='within', ax=ax)
            ax.get_legend().set_title(None)
            ylim = ax.get_ylim()
            # Make room for the legend
            ax.set_ylim((ylim[0], 1.5 * ylim[1]))
        else:
            yerr = np.array([df['stat'] - df['L_CI'], df['U_CI'] - df['stat']]) if with_ci else None
            df.plot.bar(x=grouping, y='stat', legend=False, yerr=yerr, ax=ax)
            ax.set_xlabel(None)
        ax.set_ylabel('Brain score')

    return f, ax

def channel_lineplot(x, ch_y, info, ax=None, xlabel=None, ylabel=None, ythresh=None):
    f, ax = _get_ax(ax)
    ax.axhline(0, color='k')
    spatial_cols = get_spatial_colours(info)
    # Plot threshold
    if ythresh is not None:
        ax.axhline( ythresh, color='k', linestyle=':')
        ax.axhline(-ythresh, color='k', linestyle=':')
    # Plot lines
    for ch_idx in range(len(info['chs'])):
        y = ch_y[ch_idx]
        ax.plot(x,
                y,
                color=spatial_cols[ch_idx],
                linewidth=0.75,
                alpha=0.8)
        # Add scatter points when points become uncensored
        if np.ma.is_masked(y):
            padded = np.concatenate(([True], y.mask, [True]))
            diff = np.diff(padded.astype(int))
            mask_on = np.where(diff == -1)[0]
            mask_off = np.where(diff ==  1)[0] - 1
            changes = np.concatenate([mask_on, mask_off])
            ax.scatter(x[changes],
                       y[changes],
                       color=spatial_cols[ch_idx],
                       s=4)
    # Add space for sensor legend
    ylim = ax.get_ylim()
    ax.set_ylim((ylim[0], 2*ylim[1]))
    # Show sensor legend
    from mne.viz.evoked import _get_pos_outlines, _plot_legend
    pos, outlines = _get_pos_outlines(
        info, picks=range(len(info['chs'])), sphere='auto')
    _plot_legend(pos,
                 colors=spatial_cols,
                 axis=ax,
                 bads=[],
                 outlines=outlines,
                 loc='upper left')
    # Axis labels
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # Ensure full x range is displayed
    ax.set_xlim((x[0], x[-1]))
    # Check for log scale (e.g. for frequency)
    if check_log_scale(x):
        ax.set_xscale('log')
        add_freq_landmarks(ax.xaxis)
    return f, ax

def check_log_scale(data):
    # Determine if log-scale
    if any(data == 0):
        out = False
    else:
        ratios = data[1:] / data[:-1]
        out = np.allclose(ratios, ratios[0])
    return out

def add_freq_landmarks(axis):
    freq_landmarks = np.array([1, 4, 8, 13, 20, 30, 40, 80])
    lims = axis.get_view_interval()
    in_range = (freq_landmarks > lims[0]) & (freq_landmarks < lims[1])
    freq_landmarks = freq_landmarks[in_range]
    axis.set_ticks(freq_landmarks)
    axis.set_ticklabels([str(flm) for flm in freq_landmarks])

def get_raster_axis_data(template, xdim, ydim):
    # Get data
    dim_data = {
        'time': lambda: template.times,
        'freq': lambda: template.freqs,
        'chan': lambda: np.arange(template.info['nchan']),
        'vert': lambda: np.arange(sum(len(v) for v in template.vertices)),
        'vox':  lambda: np.arange(sum(len(v) for v in template.vertices))}
    xdata = dim_data[xdim]()
    ydata = dim_data[ydim]()
    return xdata, ydata
    
def get_raster_labels(xdim, ydim):
    # Get labels
    dim_labels = {
        'time': 'Time (s)',
        'freq': 'Frequency (Hz)',
        'chan': None,
        'vert': 'Vertex index',
        'vox': 'Voxel index'}
    xlabel = dim_labels[xdim]
    ylabel = dim_labels[ydim]
    return xlabel, ylabel

def plot_labeled_raster(template, data, xdim, ydim, cmap='RdBu_r', vlabel=None, vlim=None, ax=None):
    f, ax = _get_ax(ax)
    # Plot raster data
    xdata, ydata = get_raster_axis_data(template, xdim, ydim)
    im = plot_raster(template=template,
                     xdata=xdata,
                     ydata=ydata,
                     data=data,
                     cmap=cmap,
                     vlim=vlim,
                     ax=ax)
    # Axis labels
    xlabel, ylabel = get_raster_labels(xdim, ydim)
    ax.set_xlabel(xlabel)
    if ylabel is None:
        # Channel labels
        ax.set_yticks(np.arange(template.info['nchan']))
        ax.set_yticklabels(template.info['ch_names'])
    else:
        ax.set_ylabel(ylabel)
    if vlabel is not None:
        f.colorbar(im, ax=ax).set_label(vlabel)
    # x or y axis could be frequency
    if xdim == 'freq' and ax.get_xscale() == 'log':
        add_freq_landmarks(ax.xaxis)
    if ydim == 'freq' and ax.get_yscale() == 'log':
        add_freq_landmarks(ax.yaxis)
    return f, ax
   
def plot_raster(template, xdata, ydata, data, cmap='RdBu_r', vlim=None, ax=None):
    # Just plot the data
    f, ax = _get_ax(ax)
    if vlim is None:
        vma = np.abs(data).max()
        vlim = (-vma, vma)
    im = ax.pcolormesh(xdata, ydata, data,
                       cmap=cmap,
                       vmin=vlim[0],
                       vmax=vlim[1])
    # Check for log axis scales
    if check_log_scale(xdata):
        ax.set_xscale('log')
    if check_log_scale(ydata):
        ax.set_yscale('log')
    return im

def get_spatial_colours(info):
    from mne.viz.evoked import _rgb
    locs3d = np.array([ch['loc'][:3] for ch in info['chs']])
    x, y, z = locs3d.T
    return _rgb(x, y, z)

def scree(singular_vals, which, rank, null_dist=None, null_percentile=95, ax=None):
    f, ax = _get_ax(ax)
    ax.axhline(0, color='k', linestyle='--')
    if which == 'pct-variance':
        total_variance = np.sum(singular_vals**2)
        singular_vals = 100*singular_vals**2/total_variance
    # Plot non-null 
    ax.scatter(x=np.arange(rank),
               y=singular_vals[:rank],
               c='black',
               label='Observed')
    # Plot null
    ax.scatter(x=np.arange(rank, len(singular_vals)),
               y=singular_vals[rank:],
               c='black',
               marker='x')
    ax.set_xlabel('Latent variable pair index')
    if which == 'pct-variance':
        ax.set_ylabel('Variance explained')
        ax.yaxis.set_major_formatter(ticker.PercentFormatter())
    elif which == 'singular-val':
        ax.set_ylabel('Singular value')
    # Plot permutation distribution
    if null_dist is not None:
        if which == 'pct-variance':
            null_dist = 100*null_dist**2/total_variance
        mins = null_dist.min(axis=0)
        maxs = np.percentile(null_dist, null_percentile, axis=0)
        for i in range(rank):
            if i == 0:
                label = 'Null distribution\n(up to %sth\npercentile)' % null_percentile
            else:
                label = '_nolegend_'
            ax.plot([i]*2, [mins[i], maxs[i]], 'r', label=label)
        ax.legend()
    ax.set_xticks(np.arange(len(singular_vals)))
    ax.set_xticklabels(np.arange(len(singular_vals)))
    return f, ax

def plot_niimg_4d(img, xdata, xlabel, vlabel, n_slices=10, ax=None):
    f, ax = _get_ax(ax)
    # Mask zeros
    data = img.get_fdata()
    data[data == 0] = np.nan
    # Get z indices
    n_z = data.shape[2]
    if n_slices > n_z:
        n_slices = n_z
    margin = n_z // 8
    indices = np.linspace(margin, n_z - margin - 1, n_slices, dtype=int)
    # Collect 3d spatial montages over the nonspatial dimension
    montages = []
    for idx in range(len(xdata)):
        z_slices = [np.rot90(data[:, :, i, idx]) for i in indices]
        montage = np.concatenate(z_slices, axis=0)
        montages.append(montage)
    # Plot
    img_data = np.concatenate(montages, axis=1)
    vlim = np.nanmax(np.abs(img_data))
    im = ax.imshow(img_data,
                   cmap='RdBu_r',
                   vmin=-vlim,
                   vmax=vlim)
    # Add contour for brain
    is_brain = np.isnan(img_data)
    ax.contour(is_brain, levels=[0.5], colors='black', linewidths=0.2)
    # Get nonspatial xticks
    step = data.shape[0]
    start = step/2
    stop = img_data.shape[1]
    xticks = np.arange(start, stop, step)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xdata.round(2))
    ax.set_xlabel(xlabel)
    ax.locator_params(axis='x', nbins=5)
    # Label y axis (spatial)
    step = data.shape[1]
    start = step/2
    stop = img_data.shape[0]
    yticks = np.arange(start, stop, step)
    ax.set_yticks(yticks)
    ax.set_yticklabels(indices)
    ax.set_ylabel('Axial slice')
    # Make and label colorbar
    cbar = f.colorbar(im, shrink=0.6)
    cbar.set_label(vlabel)
    return f, ax

### For plotting clusters

def plot_cluster_sizes(cluster_sizes, size_measure='pct-strong', ax=None):
    f, ax = _get_ax(ax)
    x = np.arange(len(cluster_sizes))
    ax.plot(x, cluster_sizes)
    ax.scatter(x, cluster_sizes)
    ax.set_xlabel('Cluster index')
    if size_measure == 'absolute':
        ax.set_ylabel('Cluster size (n. neural variables)')
    elif size_measure == 'pct-strong':
        ax.set_ylabel('Cluster size (% of strong saliences)')
    elif size_measure == 'pct-total':
        ax.set_ylabel('Cluster size (% of neural variables)')
    return f, ax

def plot_cluster_spatial(data, template, cluster, cluster_info, highlight, backend=None, ax=None):
    # TODO: break up into smaller functions
    f, ax = _get_ax(ax)
    # Get colorbar labels
    if cluster_info['which'] == 'saliences':
        which = 'brain salience'
    elif cluster_info['which'] == 'z-scores':
        which = 'brain salience z score'
    # set_trace()
    if highlight == 'peak':
        if template.domain == 'time':
            peak_dim = 'time'
        elif template.domain == 'freq':
            peak_dim = 'frequency'
        elif template.domain == 'time-freq':
            peak_dim = 'time and frequency'
        vlabel = '%s at peak %s' % (which, peak_dim)
    elif highlight == 'extent':
        vlabel = 'mean %s in cluster extent' % which
    elif highlight == 'exact':
        vlabel = 'mean %s in cluster' % which
    vlabel = vlabel.capitalize()
    # TODO: reorganize this function
    if template.space == 'source':
        data[~cluster['mask']] = 0
    if highlight == 'extent':
        # Get spatial data within cluster extent
        extent, _ = utils.get_cluster_extent(cluster['mask'])
        spatial_data = data[:, extent].mean(axis=-1)
    elif highlight == 'peak':
        # Get spatial data at non-spatial peak
        peak_coords = cluster['peak_coords'][1:] # skip spatial dimension
        peak_idx = (slice(None),) + peak_coords
        # spatial_data = data[:, *peak_coords]
        spatial_data = data[peak_idx]
    elif highlight == 'exact':
        masked = np.nan * data
        masked[cluster['mask']] = data[cluster['mask']]
        spatial_data = np.nanmean(masked, axis=-1)
        spatial_data[np.isnan(spatial_data)] = 0
    if template.space == 'sensor':
        if highlight in ('extent', 'exact'):
            # Highlight all sensors that are ever in the cluster
            spatial_highlight = cluster['mask'].sum(axis=-1) > 0
        elif highlight == 'peak':
            # Highlight peak sensor
            spatial_highlight = np.array([False]*template.info['nchan'])
            spatial_highlight[cluster['peak_coords'][0]] = True
        from mne.viz import plot_topomap
        if highlight == 'exact':
            image_interp = 'nearest'
            contours = 0
        else:
            # Defaults
            image_interp = 'cubic'
            contours = 6
        im, _ = plot_topomap(data=spatial_data,
                             pos=template.info,
                             axes=ax,
                             mask=spatial_highlight,
                             image_interp=image_interp,
                             contours=contours,
                             sphere='auto',
                             show=False)
        # Colorbar
        cbar = ax.figure.colorbar(im, shrink=0.6)
        cbar.ax.set_ylabel(vlabel)
    elif template.datatype == 'vol-stc':
        from nilearn import image, plotting
        spatial_data = spatial_data.reshape((-1, 1))
        # Create volume
        from mne import VolSourceEstimate
        stc = VolSourceEstimate(
            data=spatial_data,
            vertices=template.vertices,
            tmin=0, tstep=1,
            subject=template.subject
        )
        # TODO: this should happen at a higher level
        vol = stc.as_volume(src=template.src)
        # Remove time dimension
        vol = image.index_img(vol, 0)
        # Display image
        kwargs = dict(symmetric_cbar=True,
                      draw_cross=False,
                      threshold=cluster_info['threshold'],
                      axes=ax)
        if template.mri is not None:
            kwargs['bg_img'] = template.mri
        plotting.plot_stat_map(vol, **kwargs)
        # Label colorbar
        cbar_ax = f.get_axes()[-1]
        if template.mri is not None:
            vlabel_col = 'white'
        else:
            vlabel_col = 'black'
        cbar_ax.set_ylabel(vlabel, color=vlabel_col)
    return f, ax
    
def plot_cluster_butterfly(data, template, cluster, which, ythresh, highlight, ax=None):
    # Plot a cluster over non-channel margin(s)
    f, ax = _get_ax(ax)
    # Create masked data
    masked = np.ma.masked_array(data=data, mask=~cluster['mask'])
    # x axis is time or freq
    if template.datatype == 'epo':
        xdata = template.times
        xlabel = 'Time (s)'
    elif template.datatype == 'spec':
        xdata = template.freqs
        xlabel = 'Frequency (Hz)'
    else:
        raise ValueError('Butterfly plot not possible for datatype %s' % template.datatype)
    # Determine how to label data
    if which == 'saliences':
        ylabel = 'Brain salience'
    elif which == 'z-scores':
        ylabel = 'Brain salience z score'
    # Add highlighting for extent first (so that it appears behind the lines)
    if highlight == 'extent':
        handle = plot_cluster_extent(xdata, cluster, ax)
    # Line plot with censor
    f, ax = channel_lineplot(xdata,
                             masked,
                             template.info,
                             ythresh=ythresh,
                             xlabel=xlabel,
                             ylabel=ylabel,
                             ax=ax)
    # Add peak after (so that it appears in front of the lines)
    if highlight == 'peak':
        peak_t = xdata[cluster['peak_coords'][1]]
        ax.axvline(peak_t, c='k', ls=':')
        peak_y = masked.flat[cluster['peak_flat']]
        handle = ax.scatter(peak_t, peak_y,
                            c='white', edgecolors='black',
                            label='Cluster peak')
    # Annotate highlighting
    if highlight != 'exact':
        ax.legend(handles=[handle])
    return f, ax

def plot_cluster_raster_data(data, template, cluster, which, highlight, ax):
    f, ax = _get_ax(ax)
    masked = np.ma.MaskedArray(data=data, mask=~cluster['mask'])
    ydim, xdim = template.dimnames[-2:]
    if which == 'saliences':
        data_desc = 'brain salience'
    elif which == 'z-scores':
        data_desc = 'brain salience z score'
    else:
        raise ValueError(which)
    if template.domain == 'time-freq':
        # Average over spatial dimension
        masked = masked.mean(axis=0)
        name_mapping = {
            'chan': 'channels',
            'vert': 'vertices',
            'vox': 'voxels'}
        spatial_dim = name_mapping[template.dimnames[0]]
        vlabel = 'Mean %s over %s in cluster' % (data_desc, spatial_dim)
    else:
        vlabel = data_desc.capitalize()
    plot_cluster_raster(data=masked,
                        template=template,
                        cluster=cluster,
                        highlight=highlight,
                        vlabel=vlabel,
                        ax=ax)

def plot_cluster_raster(data, template, cluster, highlight='peak', cmap='RdBu_r', vlim=None, vlabel=None, ax=None):
    f, ax = _get_ax(ax)
    # Get dimensions being plotted
    ydim, xdim = template.dimnames[-2:]
    # Get axis data for raster plot
    xdata, ydata = get_raster_axis_data(template, xdim, ydim)
    # Highlight extent behind cluster
    if highlight == 'extent':
        handle = plot_cluster_extent(xdata, cluster, ax, ydata)
    # Get lims
    if vlim is None:
        absmax = np.abs(data).max()
        vlim = (-absmax, absmax)
    # Plot cluster
    f, ax = plot_labeled_raster(template=template,
                                data=data,
                                xdim=xdim,
                                ydim=ydim,
                                cmap=cmap,
                                vlabel=vlabel,
                                vlim=vlim,
                                ax=ax)
    # Highlight peak in front of cluster
    if highlight == 'peak':
        ypeak, xpeak = cluster['peak_coords'][-2:]
        handle = ax.scatter(x=xdata[xpeak],
                            y=ydata[ypeak],
                            c='white', edgecolors='black',
                            label='Cluster peak')
    if highlight != 'exact':
        ax.legend(handles=[handle],
                  loc='upper right')
    return f, ax

def get_nonspatial_dim(template):
    nonspatial_dim = template.dimnames[1]
    if nonspatial_dim == 'time':
        xdata = template.times
        xlabel = 'Time (s)'
    elif nonspatial_dim == 'freq':
        xdata = template.freqs
        xlabel = 'Frequency (Hz)'
    return xdata, xlabel

def plot_cluster_distribution(template, cluster, highlight, ax=None):
    # Plot the distribution of the cluster over non-spatial axes
    f, ax = _get_ax(ax)
    # Get label spatial dim
    spatial_dim = template.dimnames[0]
    if spatial_dim == 'vert':
        spatial_units = 'vertices'
    elif spatial_dim == 'vox':
        spatial_units = 'voxels'
    elif spatial_dim == 'chan':
        spatial_units = 'channels'
    spatial_label = 'N. %s in cluster' % spatial_units
    if len(template.dimnames) == 2:
        n_in_clust = cluster['mask'].sum(0)
        # Data and label for non-spatial dimension
        xdata, xlabel = get_nonspatial_dim(template)
        if highlight == 'extent':
            handle = plot_cluster_extent(xdata, cluster, ax)
        # Plot distribution over non-spatial dimension
        ax.plot(xdata, n_in_clust)
        if highlight == 'peak':
            peak_x = xdata[cluster['peak_coords'][1]]
            handle = ax.axvline(peak_x, c='k', ls=':',
                                label='Cluster peak')
        # Label non-spatial dim
        ax.set_xlabel(xlabel)
        if check_log_scale(xdata):
            ax.set_xscale('log')
            if template.dimnames[1] == 'freq':
                add_freq_landmarks(ax.xaxis)
        # Label spatial dim
        ax.set_ylabel(spatial_label)
        if spatial_dim == 'chan':
            ax.set_ylim((0, template.info['nchan']))
        if highlight != 'exact':
            ax.legend(handles=[handle])
    elif template.domain == 'time-freq':
        n_in_clust = cluster['mask'].sum(axis=0)
        plot_cluster_raster(data=n_in_clust,
                            template=template,
                            cluster=cluster,
                            highlight=highlight,
                            vlim=(0, n_in_clust.max()),
                            cmap='gray_r',
                            vlabel=spatial_label,
                            ax=ax)
    return f, ax

def plot_axial_slices(img, ax):
    set_trace()
    pass

def plot_marginal_brain_scores(scores, margin, labels, template, grouping, ax=None):
    # Combine labels and scores into one dataframe
    # df = labels.assign(scores=scores)
    if margin in ['time', 'freq']:
        out = _plot_marginal_brain_scores_1d(scores, margin, labels, template, grouping, ax)
    elif margin in ['chan', 'time-freq']:
        out = _plot_marginal_brain_scores_2d(scores, margin, labels, template, grouping, ax)
    return out

def _plot_marginal_brain_scores_1d(scores, margin, labels, template, grouping, ax=None):
    # 1-dimensional
    if margin == 'time':
        x = template.times
        xlabel = 'Time (s)'
    elif margin == 'freq':
        x = template.freqs
        xlabel = 'Frequency (Hz)'
    
    if grouping == 'both':
        # Line plots faceted by between condition and coloured by within condition
        df = labels.copy()
        df['scores'] = scores
        f, ax = plt.subplots(nrows=df['between'].nunique(),
                             sharex=True,
                             sharey=True,
                             layout='constrained')
        for idx, (btwn, sub_df) in enumerate(df.groupby('between')):
            btwn_ax = ax[idx]
            btwn_ax.set_title(btwn)
            for _, row in sub_df.iterrows():
                btwn_ax.plot(x, row['scores'], label=row['within'])
        ax[0].legend()
        f.supxlabel(xlabel)
        f.supylabel('Brain score')
    else:
        # Line plots coloured by condition
        f, ax = plt.subplots()
        for score, label in zip(scores, labels[grouping]):
            ax.plot(x, score, label=label)
        ax.legend()
        ax.set_ylabel('Brain score')
        ax.set_xlabel(xlabel)
        # Check for log x scale
        if check_log_scale(x):
            ax.set_xscale('log')
            if margin == 'freq':
                add_freq_landmarks(ax.xaxis)
    return f, ax

def _plot_marginal_brain_scores_2d(scores, margin, labels, template, grouping, ax=None):
    df = labels.copy()
    df['scores'] = scores
    vlim = np.abs(np.stack(df['scores'])).max()
    # Set up axes---separate axis per condition
    if grouping == 'both':
        f, ax = plt.subplots(nrows=df['between'].nunique(),
                             ncols=df['within'].nunique(),
                             sharex=True, sharey=True,
                             squeeze=False)
    else:
        f, ax = plt.subplots(ncols=df[grouping].nunique(),
                             sharex=True, sharey=True,
                             squeeze=False)
    # Plots
    for idx, row in df.iterrows():
        curr_ax = ax.flat[idx]
        if margin == 'chan':
            from mne.viz import plot_topomap
            plot_topomap(
                data=row['scores'],
                pos=template.info,
                vlim=(-vlim, vlim),
                axes=curr_ax,
                show=False)
        elif margin == 'time-freq':
            xdata, ydata = get_raster_axis_data(template,
                                                xdim='time',
                                                ydim='freq')
            plot_raster(template=template,
                        xdata=template.times,
                        ydata=template.freqs,
                        data=scores[idx],
                        vlim=(-vlim, vlim),
                        ax=curr_ax)
    # Shared colour bar
    cmap = cm.RdBu_r
    norm = colors.Normalize(vmin=-vlim, vmax=vlim)
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = f.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label('Brain score')
    # Label x and y axes
    if margin == 'time-freq':
        f.supxlabel('Time (s)')
        f.supylabel('Frequency (Hz)')
        if check_log_scale(template.freqs):
            for curr_ax in ax[:, 0]:
                add_freq_landmarks(curr_ax.yaxis)
    # Label columns
    if grouping == 'both':
        row_labels = df['within'].unique()
    else:
        row_labels = df[grouping].unique()
    for curr_ax, label in zip(ax[0, :], row_labels):
        curr_ax.set_title(label)
    if grouping == 'both':
        # Label rows
        for curr_ax, label in zip(ax[:, -1], df['between'].unique()):
            curr_ax.yaxis.set_label_position('right')
            curr_ax.annotate(label,
                             xy=(0, 0.5),
                             # xytext=(-curr_ax.yaxis.labelpad - 24, 0),
                             xytext=(curr_ax.yaxis.labelpad, 5),
                             xycoords=curr_ax.yaxis.label,
                             textcoords="offset points",
                             fontsize=12, ha="left", va="center")

def plot_cluster_extent(xdata, cluster, ax, ydata=None):
    in_extent, lim_pairs = utils.get_cluster_extent(cluster['mask'])
    if in_extent.ndim == 1:
        handle = ax.fill_between(xdata, 0, 1, where=in_extent,
                                 color='lightgray',
                                 transform=ax.get_xaxis_transform(), # fill whole y axis
                                 label='Cluster extent')
    else:
        cmap = colors.ListedColormap(['white', 'lightgray'])
        ax.pcolormesh(xdata,
                      ydata,
                      in_extent,
                      cmap=cmap)
        handle = patches.Patch(facecolor='lightgray',
                               edgecolor='none',
                               label='Cluster extent')
    return handle
