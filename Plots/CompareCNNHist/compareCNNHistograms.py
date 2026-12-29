import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import mplhep as hep


root_path = os.path.abspath(__file__)
path = os.path.dirname(root_path)

plt.rcParams['savefig.directory'] = os.path.dirname(path)
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

hep.style.use("ATLAS")

n_janelamento = 7
ocupacoes = [0]
CNN= 3


def PlotHistrogramasAmpitude():
    base_path = os.path.dirname(os.path.dirname(path))
    ocupacoes = [10,50,80,100]
    total_inches_image = 6.32
    fontSize = 24
    fig, (ax) = plt.subplots(2, 2, figsize=(15, 6))
    ax = ax.flatten()
    cnn8_color ="#0BBE65"
    of_color = '#9900ff'

    for idx, ocupacao in enumerate(ocupacoes):
        if ocupacao == 10 or ocupacao==50:
            CNN = 5
            cnn_color = "#1A1A1A"
        elif ocupacao==80 or ocupacao==100:
            CNN=3
            cnn_color = "#B0B0B0"

        # CNN8
        cnn8_data_path = os.path.join(base_path,f'RedeNeuralConvolucional', f'CNN_8',f'results_ocupacao_{ocupacao}.npz')      
        cnn8_data = np.load(cnn8_data_path)
        cnn8_error = cnn8_data['error']
        #CNN
        cnn_data_path = os.path.join(base_path,f'RedeNeuralConvolucional', f'CNN_{CNN}',f'results_ocupacao_{ocupacao}.npz')      
        cnn_data = np.load(cnn_data_path)
        cnn_error = cnn_data['error']
        #OF
        of_data_path = os.path.join(base_path,f'FiltroOtimo',f'AmplitudeEstimada_OF', f'janelamento_{n_janelamento}',f'results_occupation_{ocupacao}.npz')      
        of_data = np.load(of_data_path)
        of_error = of_data['error']
        
        min_global = min(np.min(of_error), np.min(cnn_error), np.min(cnn8_error) )
        max_global = max(np.max(of_error), np.max(cnn_error), np.max(cnn8_error))
        bins = 150
        common_bins = np.linspace(min_global, max_global, bins)
        ax[idx].hist(of_error, bins = common_bins,histtype='step', color=of_color, linewidth=2, label= fr'$\mu = {np.mean(of_error):.2f}, \sigma = {np.std(of_error):.2f}$')
        ax[idx].hist(cnn_error, bins = common_bins,histtype='step', color=cnn_color, linewidth=2, label= fr'$\mu = {np.mean(cnn_error):.2f}, \sigma = {np.std(cnn_error):.2f}$')
        ax[idx].hist(cnn8_error, bins = common_bins,histtype='step', color=cnn8_color, linewidth=2, label= fr'$\mu = {np.mean(cnn8_error):.2f}, \sigma = {np.std(cnn8_error):.2f}$', zorder=8, linestyle='-.')
        ax[idx].text(-0.15, 1.12, f'({chr(97+idx)})', transform=ax[idx].transAxes, fontsize=fontSize+6, va='top')
        ax[idx].set_xlabel(f'Erro de estimação de amplitude (ADC Counts)', fontsize=fontSize)
        ax[idx].set_ylabel('Número de eventos', fontsize=fontSize)
        ax[idx].legend(loc='upper right', fontsize=fontSize-8)
        ax[idx].grid(True, alpha=0.3)
        ax[idx].tick_params(axis='both', which='major', labelsize=20)
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        formatter.set_useOffset(True)
        ax[idx].yaxis.set_major_formatter(formatter)
        if idx==0:
            ax[idx].set_xlim(-20,20)
        elif idx==1:
            ax[idx].set_xlim(-75,75)
        else:
            ax[idx].set_xlim(-100,100)
        # elif idx==1:
        #     ax[idx].set_xlim(-200,100)
        # elif idx==2:
        #     ax[idx].set_xlim(-300,100)
        # elif idx==3:
        #     ax[idx].set_xlim(-300,200)

    handles = []
    labels = []
    
    cnn_types = ['CNN-3', 'CNN-5']
    handles.append(plt.Line2D([0], [0], color=of_color, linewidth=2))
    labels.append('OF')
    unique_cnns = list(cnn_types)
    for cnn_type in unique_cnns:
        if cnn_type == "CNN-3":
            color = "#B0B0B0"
        else: 
            color = "#1A1A1A"
       
        handles.append(plt.Line2D([0], [0], color=color, linewidth=2))
        labels.append(cnn_type)

    handles.append(plt.Line2D([0], [0], color=cnn8_color, linewidth=2, linestyle='-.'))
    labels.append('CNN-8')

    fig.legend(
        handles, labels,
        loc='upper center',
        ncol=len(handles),
        bbox_to_anchor=(0.49, 1.05),
        frameon=False,
        fontsize=fontSize-1
    )
    # plt.tight_layout()
    plt.subplots_adjust(hspace=0.4)
    plt.show()

def PlotHistrogramasPhase():
    base_path = os.path.dirname(os.path.dirname(path))
    ocupacoes = [10,50,80,100]
    total_inches_image = 6.32
    fontSize = 24
    fig, (ax) = plt.subplots(2, 2, figsize=(15, 6))
    ax = ax.flatten()
    cnn8_color ="#0BBE65"
    real_amplitude_color = "#FA3232"
    of_color = '#9900ff'
    for idx, ocupacao in enumerate(ocupacoes):
        if ocupacao == 10 or ocupacao==50:
            CNN = 5
            cnn_color = "#1A1A1A"
        elif ocupacao==80 or ocupacao==100:
            CNN=3
            cnn_color = "#B0B0B0"

        # CNN8
        cnn8_data_path = os.path.join(base_path,f'FiltroOtimo',f'FaseEstimada_CNN', f'janelamento_{n_janelamento}',f'CNN_8',f'phase_cnn_occupation_{ocupacao}.npz')      
        cnn8_data = np.load(cnn8_data_path)
        cnn8_error = cnn8_data['error']
        #CNN
        cnn_data_path = os.path.join(base_path,f'FiltroOtimo',f'FaseEstimada_CNN', f'janelamento_{n_janelamento}',f'CNN_{CNN}',f'phase_cnn_occupation_{ocupacao}.npz')      
        cnn_data = np.load(cnn_data_path)
        cnn_error = cnn_data['error']
        # Real Amplitude
        real_amplitude_data_path = os.path.join(base_path,f'FiltroOtimo',f'FaseEstimada_RealAmplitude', f'janelamento_{n_janelamento}',f'phase_real_amplitude_occupation_{ocupacao}.npz')      
        real_amplitude_data = np.load(real_amplitude_data_path)
        real_amplitude_error = real_amplitude_data['error']

        of_data_path = os.path.join(base_path,f'FiltroOtimo',f'AmplitudeEstimada_OF', f'janelamento_{n_janelamento}',f'results_occupation_{ocupacao}.npz')      
        of_data = np.load(of_data_path)
        of_error = of_data['error']
        min_global = min(np.min(of_error), np.min(cnn_error), np.min(cnn8_error) )
        max_global = max(np.max(of_error), np.max(cnn_error), np.max(cnn8_error))
        bins = 150
        common_bins = np.linspace(min_global, max_global, bins)
        ax[idx].hist(of_error, bins = common_bins,histtype='step', color=of_color, linewidth=3, label= fr'$\mu = {np.mean(of_error):.2f}, \sigma = {np.std(of_error):.2f}$', zorder=-5)
        ax[idx].hist(real_amplitude_error, bins= common_bins, histtype='step',color=real_amplitude_color, linewidth=3, linestyle='dashed', label= fr'$\mu = {np.mean(real_amplitude_error):.2f}, \sigma = {np.std(real_amplitude_error):.2f}$', zorder=4 )
        ax[idx].hist(cnn_error, bins = common_bins,histtype='step', color=cnn_color, linewidth=3, label= fr'$\mu = {np.mean(cnn_error):.2f}, \sigma = {np.std(cnn_error):.2f}$')
        ax[idx].hist(cnn8_error, bins = common_bins,histtype='step', color=cnn8_color, linewidth=3, linestyle='-.', label= fr'$\mu = {np.mean(cnn8_error):.2f}, \sigma = {np.std(cnn8_error):.2f}$', zorder =5)

        ax[idx].text(-0.15, 1.12, f'({chr(97+idx)})', transform=ax[idx].transAxes, fontsize=fontSize+6, va='top')
        ax[idx].set_xlabel(f' (ns)', fontsize=fontSize)
        ax[idx].set_ylabel('Number of events', fontsize=fontSize)
        ax[idx].grid(True, alpha=0.3)
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        formatter.set_useOffset(True)
        ax[idx].yaxis.set_major_formatter(formatter)
        ax[idx].set_xlim(-400,400)
    handles = []
    labels = []
    
    handles.append(plt.Line2D([0], [0], color=cnn8_color, linewidth=2, linestyle='dotted'))
    labels.append('CNN-8')
    handles.append(plt.Line2D([0], [0], color=real_amplitude_color, linewidth=2, linestyle='dashed'))
    labels.append('Real Amplitude')
    cnn_types = ['CNN-3', 'CNN-5']
    unique_cnns = list(cnn_types)
    for cnn_type in unique_cnns:
        if cnn_type == "CNN-5":
            color = "#1A1A1A"
        else: 
            color = "#B0B0B0"
       
        handles.append(plt.Line2D([0], [0], color=color, linewidth=2))
        labels.append(cnn_type)

    fig.legend(
        handles, labels,
        loc='upper center',
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.9999),
        frameon=False,
        fontsize=fontSize
    )
    # plt.tight_layout()
    plt.subplots_adjust(hspace=0.4)
    plt.show()

def PlotErros():
    ocupacoes = [10,50,80,100]
    total_inches_image = 6.32
    fontSize = 24
    fig, (ax) = plt.subplots(2, 2, figsize=(15, 6))
    ax = ax.flatten()
    cnn8_color ="#0BBE65"
    real_amplitude_color = "#FA3232"
    base_path = os.path.dirname(os.path.dirname(path))
    plots_path = os.path.join(base_path, "Plots")
    for idx, ocupacao in enumerate(ocupacoes):
        if ocupacao == 10 or ocupacao==50:
            CNN = 5
            cnn_color = "#1A1A1A"
        elif ocupacao==80 or ocupacao==100:
            CNN=3
            cnn_color = "#B0B0B0"

        # CNN8
        data_cnn8_path = os.path.join(plots_path, 'Dados', 'CNN_ErrorxRealPhase', f'janelamento_{n_janelamento}', 'CNN_8', f'errorxreal_{ocupacao}.npz')
        data_cnn8 = np.load(data_cnn8_path, allow_pickle=True)
        stats_por_intervalo_cnn8 = data_cnn8['stats_por_intervalo'].item()
        stats_por_intervalo_cnn8_amplitude = data_cnn8['stats_por_intervalo_amplitude'].item()
        # # CNN
        data_cnn_path = os.path.join(plots_path, "Dados", "CNN_ErrorxRealPhase",f'janelamento_{n_janelamento}', f'CNN_{CNN}', f'errorxreal_{ocupacao}.npz')
        data_cnn = np.load(data_cnn_path, allow_pickle=True)
        stats_por_intervalo_cnn = data_cnn['stats_por_intervalo'].item()
        stats_por_intervalo_cnn_amplitude = data_cnn['stats_por_intervalo_amplitude'].item()

        # Real Amplitude
        data_real_amplitude_path = os.path.join(plots_path, "Dados", "RealAmplitude_ErrorxRealPhase", f'janelamento_{n_janelamento}', f'errorxreal_{ocupacao}.npz')
        data_real_amplitude = np.load(data_real_amplitude_path, allow_pickle=True)
        stats_por_intervalo_real_amplitude = data_real_amplitude['stats_por_intervalo'].item()
        stats_por_intervalo_real_amplitude_ = data_real_amplitude['stats_por_intervalo_amplitude'].item()

        if stats_por_intervalo_cnn8_amplitude and stats_por_intervalo_cnn_amplitude and stats_por_intervalo_real_amplitude_:
            medias_cnn8 = [stats['media'] for stats in stats_por_intervalo_cnn8_amplitude.values()]
            labels_cnn8 = list(stats_por_intervalo_cnn8_amplitude.keys())

            medias_cnn = [stats['media'] for stats in stats_por_intervalo_cnn_amplitude.values()]
            labels_cnn = list(stats_por_intervalo_cnn_amplitude.keys())

            medias_real_amplitude = [stats['media'] for stats in stats_por_intervalo_real_amplitude_.values()]
            labels_real_amplitude = list(stats_por_intervalo_real_amplitude_.keys())

            ax[idx].plot(range(len(labels_cnn8)), medias_cnn8, marker='o', color=cnn8_color)
            ax[idx].plot(range(len(labels_cnn)), medias_cnn, marker='o', color=cnn_color)
            ax[idx].plot(range(len(labels_real_amplitude)), medias_real_amplitude, linestyle=':', marker='*', color=real_amplitude_color)
            ax[idx].text(-0.15, 1.12, f'({chr(97+idx)})', transform=ax[idx].transAxes, fontsize=fontSize+6, va='top')
            ax[idx].set_xticks(range(len(labels_cnn8)))
            ax[idx].set_xticklabels(labels_cnn8, rotation=45, ha='right',fontsize=fontSize-17)
            ax[idx].set_xlabel(f'Real Amplitude(ADC Counts)', fontsize=fontSize-8)
            ax[idx].set_ylabel('Mean Error Values\nPhase Estimation (ns)', fontsize=fontSize-8)
            ax[idx].grid(True, alpha=0.3)
    handles = []
    labels = []
    
    handles.append(plt.Line2D([0], [0], color=cnn8_color, linewidth=2))
    labels.append('CNN-8')
    handles.append(plt.Line2D([0], [0], color=real_amplitude_color, linewidth=2, linestyle=':', marker='*',))
    labels.append('Real Amplitude')
    cnn_types = ['CNN-3', 'CNN-5']
    unique_cnns = list(set(cnn_types))
    for cnn_type in unique_cnns:
        if cnn_type == "CNN-5":
            color = "#1A1A1A"
        else: 
            color = "#B0B0B0"
       
        handles.append(plt.Line2D([0], [0], color=color, linewidth=2))
        labels.append(cnn_type)

    fig.legend(
        handles, labels,
        loc='upper center',
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.9999),
        frameon=False,
        fontsize=fontSize
    )
    # plt.tight_layout()
    plt.subplots_adjust(hspace=0.5)
    plt.show()

def PlotDispersions():
    ocupacoes = [10,50,80,100]
    total_inches_image = 6.32
    fontSize = 24
    fig, (ax) = plt.subplots(2, 2, figsize=(15, 6))
    ax = ax.flatten()
    cnn8_color ="#0BBE65"
    real_amplitude_color = "#FA3232"
    base_path = os.path.dirname(os.path.dirname(path))
    plots_path = os.path.join(base_path, "Plots")

    for idx, ocupacao in enumerate(ocupacoes):
        if ocupacao == 10 or ocupacao==50:
            CNN = 5
            cnn_color = "#1A1A1A"
        elif ocupacao==80 or ocupacao==100:
            CNN=3
            cnn_color = "#B0B0B0"

        # CNN8
        data_cnn8_path = os.path.join(plots_path, "Dados", "CNN_ErrorxRealPhase", f'janelamento_{n_janelamento}', f'CNN_8', f'errorxreal_{ocupacao}.npz')
        data_cnn8 = np.load(data_cnn8_path, allow_pickle=True)
        stats_por_intervalo_cnn8 = data_cnn8['stats_por_intervalo'].item()
        stats_por_intervalo_cnn8_amplitude = data_cnn8['stats_por_intervalo_amplitude'].item()
        # # CNN
        data_cnn_path = os.path.join(plots_path, "Dados", "CNN_ErrorxRealPhase", f'janelamento_{n_janelamento}', f'CNN_{CNN}', f'errorxreal_{ocupacao}.npz')
        data_cnn = np.load(data_cnn_path, allow_pickle=True)
        stats_por_intervalo_cnn = data_cnn['stats_por_intervalo'].item()
        stats_por_intervalo_cnn_amplitude = data_cnn['stats_por_intervalo_amplitude'].item()

        # Real Amplitude
        data_real_amplitude_path = os.path.join(plots_path, "Dados", "RealAmplitude_ErrorxRealPhase", f'janelamento_{n_janelamento}', f'errorxreal_{ocupacao}.npz')
        data_real_amplitude = np.load(data_real_amplitude_path, allow_pickle=True)
        stats_por_intervalo_real_amplitude = data_real_amplitude['stats_por_intervalo'].item()
        stats_por_intervalo_real_amplitude_ = data_real_amplitude['stats_por_intervalo_amplitude'].item()
        
        if stats_por_intervalo_cnn8_amplitude and stats_por_intervalo_cnn_amplitude and stats_por_intervalo_real_amplitude_:
            desvios_cnn8 = [stats['std'] for stats in stats_por_intervalo_cnn8_amplitude.values()]
            labels_cnn8 = list(stats_por_intervalo_cnn8_amplitude.keys())

            desvios_cnn = [stats['std'] for stats in stats_por_intervalo_cnn_amplitude.values()]
            labels_cnn = list(stats_por_intervalo_cnn_amplitude.keys())

            desvios_real_amplitude = [stats['std'] for stats in stats_por_intervalo_real_amplitude_.values()]
            labels_real_amplitude = list(stats_por_intervalo_real_amplitude_.keys())

            ax[idx].plot(range(len(labels_cnn8)), desvios_cnn8, marker='o',   color=cnn8_color)
            ax[idx].plot(range(len(labels_cnn)), desvios_cnn, marker='o',   color=cnn_color)
            ax[idx].plot(range(len(labels_real_amplitude)), desvios_real_amplitude, linestyle=':', marker='*', color=real_amplitude_color)
            ax[idx].set_xticks(range(len(labels_cnn8)))
            ax[idx].set_xticklabels(labels_cnn8, rotation=45, ha='right',fontsize=fontSize-17)
            ax[idx].tick_params(axis='y', which='major', labelsize=14)
            ax[idx].text(-0.15, 1.12, f'({chr(97+idx)})', transform=ax[idx].transAxes, fontsize=fontSize+6, va='top')
            ax[idx].set_xlabel(f'Real Amplitude(ADC Counts)', fontsize = fontSize-8)
            ax[idx].set_ylabel('Mean Dispersion Values\nPhase Estimation (ns)', fontsize = fontSize-8)
            ax[idx].grid(True, alpha=0.3)
    handles = []
    labels = []
    
    handles.append(plt.Line2D([0], [0], color=cnn8_color, linewidth=2))
    labels.append('CNN-8')
    handles.append(plt.Line2D([0], [0], color=real_amplitude_color, linewidth=2, linestyle=':', marker='*',))
    labels.append('Real Amplitude')
    cnn_types = ['CNN-3', 'CNN-5']
    unique_cnns = list(set(cnn_types))
    for cnn_type in unique_cnns:
        if cnn_type == "CNN-5":
            color = "#1A1A1A"
        else: 
            color = "#B0B0B0"
       
        handles.append(plt.Line2D([0], [0], color=color, linewidth=2))
        labels.append(cnn_type)

    fig.legend(
        handles, labels,
        loc='upper center',
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.9999),
        frameon=False,
        fontsize=fontSize
    )
    # plt.tight_layout()
    plt.subplots_adjust(hspace=0.5)
    plt.show()


def filtrar_ate_750(labels, desvios, limite=750):
    indices = [i for i, label in enumerate(labels) if float(label.split(' \u2013 ')[1]) <= limite]
    return [labels[i] for i in indices], [desvios[i] for i in indices]


def PlotDispersions1():
    ocupacoes = [10,50,80,100]
    total_inches_image = 6.32
    fontSize = 24
    fig, (ax) = plt.subplots(2, 2, figsize=(15, 6))
    ax = ax.flatten()
    cnn8_color ="#0BBE65"
    real_amplitude_color = "#FA3232"
    base_path = os.path.dirname(os.path.dirname(path))
    plots_path = os.path.join(base_path, "Plots")

    for idx, ocupacao in enumerate(ocupacoes):
        if ocupacao == 10 or ocupacao==50:
            CNN = 5
            cnn_color = "#1A1A1A"
        elif ocupacao==80 or ocupacao==100:
            CNN=3
            cnn_color = "#B0B0B0"

        # CNN8
        data_cnn8_path = os.path.join(plots_path, "Dados", "CNN_ErrorxRealPhase", f'janelamento_{n_janelamento}', f'CNN_8', f'errorxreal_{ocupacao}.npz')
        data_cnn8 = np.load(data_cnn8_path, allow_pickle=True)
        stats_por_intervalo_cnn8 = data_cnn8['stats_por_intervalo'].item()
        stats_por_intervalo_cnn8_amplitude = data_cnn8['stats_por_intervalo_amplitude'].item()
        # # CNN
        data_cnn_path = os.path.join(plots_path, "Dados", "CNN_ErrorxRealPhase", f'janelamento_{n_janelamento}', f'CNN_{CNN}', f'errorxreal_{ocupacao}.npz')
        data_cnn = np.load(data_cnn_path, allow_pickle=True)
        stats_por_intervalo_cnn = data_cnn['stats_por_intervalo'].item()
        stats_por_intervalo_cnn_amplitude = data_cnn['stats_por_intervalo_amplitude'].item()

        # Real Amplitude
        data_real_amplitude_path = os.path.join(plots_path, "Dados", "RealAmplitude_ErrorxRealPhase", f'janelamento_{n_janelamento}', f'errorxreal_{ocupacao}.npz')
        data_real_amplitude = np.load(data_real_amplitude_path, allow_pickle=True)
        stats_por_intervalo_real_amplitude = data_real_amplitude['stats_por_intervalo'].item()
        stats_por_intervalo_real_amplitude_ = data_real_amplitude['stats_por_intervalo_amplitude'].item()
        
        if stats_por_intervalo_cnn8_amplitude and stats_por_intervalo_cnn_amplitude and stats_por_intervalo_real_amplitude_:
            desvios_cnn8 = [stats['std'] for stats in stats_por_intervalo_cnn8_amplitude.values()]
            labels_cnn8 = list(stats_por_intervalo_cnn8_amplitude.keys())

            desvios_cnn = [stats['std'] for stats in stats_por_intervalo_cnn_amplitude.values()]
            labels_cnn = list(stats_por_intervalo_cnn_amplitude.keys())

            desvios_real_amplitude = [stats['std'] for stats in stats_por_intervalo_real_amplitude_.values()]
            labels_real_amplitude = list(stats_por_intervalo_real_amplitude_.keys())

            labels_cnn8, desvios_cnn8 = filtrar_ate_750(labels_cnn8, desvios_cnn8)
            labels_cnn, desvios_cnn = filtrar_ate_750(labels_cnn, desvios_cnn)
            labels_real_amplitude, desvios_real_amplitude = filtrar_ate_750(labels_real_amplitude, desvios_real_amplitude)

            ax[idx].plot(range(len(labels_cnn8)), desvios_cnn8, marker='o',   color=cnn8_color)
            ax[idx].plot(range(len(labels_cnn)), desvios_cnn, marker='o',   color=cnn_color)
            ax[idx].plot(range(len(labels_real_amplitude)), desvios_real_amplitude, linestyle=':', marker='*', color=real_amplitude_color)
            ax[idx].set_xticks(range(len(labels_cnn8)))
            ax[idx].set_xticklabels(labels_cnn8, rotation=25, ha='right',fontsize=fontSize-12)
            ax[idx].tick_params(axis='y', which='major', labelsize=14)
            ax[idx].text(-0.15, 1.12, f'({chr(97+idx)})', transform=ax[idx].transAxes, fontsize=fontSize+4, va='top')
            ax[idx].set_xlabel(f'Real Amplitude(ADC Counts)', fontsize = fontSize-8)
            ax[idx].set_ylabel('Mean Dispersion Values\nPhase Estimation (ns)', fontsize = fontSize-8)
            ax[idx].grid(True, alpha=0.3)
    handles = []
    labels = []
    
    handles.append(plt.Line2D([0], [0], color=cnn8_color, linewidth=2))
    labels.append('CNN-8')
    handles.append(plt.Line2D([0], [0], color=real_amplitude_color, linewidth=2, linestyle=':', marker='*',))
    labels.append('Real Amplitude')
    cnn_types = ['CNN-3', 'CNN-5']
    unique_cnns = list(set(cnn_types))
    for cnn_type in unique_cnns:
        if cnn_type == "CNN-5":
            color = "#1A1A1A"
        else: 
            color = "#B0B0B0"
       
        handles.append(plt.Line2D([0], [0], color=color, linewidth=2))
        labels.append(cnn_type)

    fig.legend(
        handles, labels,
        loc='upper center',
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.9999),
        frameon=False,
        fontsize=fontSize
    )
    # plt.tight_layout()
    plt.subplots_adjust(hspace=0.5)
    plt.show()

# PlotHistrogramasAmpitude()
# PlotHistrogramasPhase()
# PlotErros()
# PlotDispersions()
# PlotDispersions1()