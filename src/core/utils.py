"""
StarGAN v2
Copyright (c) 2020-present NAVER Corp.

This work is licensed under the Creative Commons Attribution-NonCommercial
4.0 International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-nc/4.0/ or send a letter to
Creative Commons, PO Box 1866, Mountain View, CA 94042, USA.
"""

import os
from os.path import join as ospj
import matplotlib.pyplot as plt
import json
import csv
import re
import glob
from shutil import copyfile

from tqdm import tqdm
import ffmpeg

import math
from scipy import stats
import pandas as pd
import pydicom

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.utils as vutils
from PIL import Image, ImageColor, ImageDraw, ImageFont

# Definisce una funzione extract_metadata che estrae metadati (coordinate polmonari e dimensioni di riferimento)
# dai file di input forniti tramite args
def extract_metadata(args):

    coords_dict = {}

    # Apre il file CSV che contiene le coordinate dei polmoni (specificato tramite args.coords_lungs_dir)
    # e crea un csv.reader per leggere il file riga per riga.
    with open(args.coords_lungs_dir, newline='') as coords_csv:
        coords_reader = csv.reader(coords_csv)

        for i, row in enumerate(coords_reader):

            if i > 0:
                patientID = (row[0].split('.'))[0] # Per ogni riga del file (esclusa la prima, che è l'header), estrae l'ID del paziente.

                # Estrae le coordinate iniziali e finali (in x e y) per ogni paziente e le memorizza in un dizionario
                # (coords_dict) con l'ID del paziente come chiave.
                start_x = row[1]
                start_y = row[2]

                end_x = row[4]
                end_y = row[5]

                coords_dict[patientID] = [start_x, start_y, end_x, end_y]

    # Apre un altro file che contiene le dimensioni di riferimento (specificato da args.ref_dims_dir) e prepara
    # un dizionario (reference_dims) per memorizzarle.
    reference_dims = {}
    with open(args.ref_dims_dir, "r") as dims_file:

        # Legge ogni riga del file dims_file, separa il contenuto per ":" e assegna la prima parte (axis) come la chiave.
        for line in dims_file:
            line_list = line.strip().split(':')
            axis = line_list[0]
            if re.search('scale_factor', axis) != None:
                ref_dim = float(line_list[1])
            else:
                ref_dim = int(line_list[1])
            reference_dims[axis] = ref_dim

    return coords_dict, reference_dims # Restituisce i due dizionari creati: uno con le coordinate dei polmoni (coords_dict)
                                       # e uno con le dimensioni di riferimento (reference_dims).

def get_domains_sizes(directories): # Definisce una funzione get_domains_sizes che calcola la dimensione di ogni dominio nei dataset.
    domains_sizes = {}
    domains = []
    # Per ogni directory nel dataset, percorre la struttura delle cartelle usando os.walk(). Se trova sottocartelle,
    # aggiorna la lista domains con i nomi di queste.
    for directory in directories:
        for idx, (root, dirs, files) in enumerate(os.walk(directory)):
            if len(dirs) > 0:
                domains = dirs
            # Se non ci sono altre sottocartelle, significa che siamo in una cartella che contiene file (immagini). Aggiunge
            # il numero di file per ciascun dominio nel dizionario domains_sizes.
            else:
                current_domain = domains[idx-1]
                if current_domain not in domains_sizes:
                    domains_sizes[current_domain] = len(files)
                else:
                    domains_sizes[current_domain] += len(files)
    return domains_sizes # Restituisce il dizionario che contiene la dimensione (numero di file) per ogni dominio.


# Definisce una funzione sort_domains_by_size che ordina i domini per dimensione. Usa la funzione get_domains_sizes per
# ottenere le dimensioni e poi ordina il risultato dal più grande al più piccolo.
def sort_domains_by_size(directories):
    domains_sizes = get_domains_sizes(directories)
    #print("la size dei domini è:", domains_sizes)
    sorted_domains = sorted(domains_sizes.items(), key=lambda x: x[1], reverse=True)
    return [folder[0] for folder in sorted_domains]

# Definisce la funzione compute_T_tests per eseguire dei test T tra domini diversi.
def compute_T_tests(args, domains):

    VOLUMES_OF_INTEREST_PATH = args.val_img_dir # path delle immagini di val

    """domains = sort_domains_by_size(VOLUMES_OF_INTEREST_PATH)
    domains = domains[:args.num_domains]
    domains.sort()"""
    # Per ogni dominio, legge i file DICOM delle immagini di validazione e raccoglie gli ID dei pazienti associati
    # in volumes_of_interest.
    volumes_of_interest = []
    for folder_dom in domains: # itera su ciascun dominio in domains
        # Per ogni dominio, costruisce il percorso della cartella con i file DICOM corrispondenti e ottiene la lista
        # dei file contenuti in essa.
        FOLDER_DOM_PATH = os.path.join(VOLUMES_OF_INTEREST_PATH, folder_dom)
        folder_dom_list = os.listdir(FOLDER_DOM_PATH)
        # Per ogni file DICOM nella directory, legge i dati DICOM usando pydicom.dcmread e ne estrae l'ID del paziente (patientID).
        # Se l'ID non è già nella lista volumes_of_interest, lo aggiunge.
        for f_dcm in folder_dom_list:
            F_DCM_PATH = os.path.join(FOLDER_DOM_PATH, f_dcm)
            dcm_read = pydicom.dcmread(F_DCM_PATH)
            patientID = dcm_read.PatientID
            if patientID not in volumes_of_interest:
                volumes_of_interest.append(patientID)
    #print(volumes_of_interest)

    data = pd.read_csv(args.fr_per_slice) # carica un csv con features radiomiche per ogni slice di immagine

    # Crea una maschera per selezionare solo le righe del CSV che contengono i pazienti presenti nella lista volumes_of_interest.
    # Applica il filtro e sovrascrive data con i risultati filtrati.
    mask = data['patientID'].isin(volumes_of_interest)
    data = data[mask]
    #print(data)

    # Raggruppa i dati per patientID, domain e feature_name e calcola la media delle feature per ciascun gruppo,
    # ignorando la colonna slice_num
    features_mean = data.drop("slice_num", axis=1).groupby(['patientID', 'domain', 'feature_name']).mean()
    # Poi, raggruppa ulteriormente i dati per domain.
    domains_grouped = features_mean.groupby('domain')

    feature_per_volume_csv = ospj(args.current_expr_dir, '%01d_feature_per_volume.csv' % (args.num_domains)) # Definisce il percorso del file CSV in cui
                                                                                                             # saranno salvate le feature per volume, usando il numero
                                                                                                             #  di domini specificato (args.num_domains).
    # Apre il file CSV in modalità scrittura e crea un oggetto csv.writer per scrivere le righe nel file.
    with open(feature_per_volume_csv, "w", newline="") as f_csv:
        writer = csv.writer(f_csv)

        features_dict = {} # dizionario per memorizzare le features del dominio
        domains = []  # lista che memorizza i nomi dei domini
        for domain, df_domain in domains_grouped: # itera sui dati raggrupati per dominio
            # print("### QUESTO E' IL DOMINIO:", domain, "###")
            features_grouped = df_domain.groupby("feature_name") # e raggruppa ulteriormente per feature_name
            domains.append(domain)
            # Per ogni feature in ciascun dominio, crea un vettore di feature (fr_vector) e lo scrive nel file CSV,
            # insieme al nome della feature e al dominio.
            for f, df_feature in features_grouped:
                # print("### LA FEATURE E':", f, "###")
                # print(df_feature)
                fr_vector = [float(elem) for elem in df_feature['feature_value']]
                writer.writerow([f, domain, fr_vector])

                # Se la feature f non è già nel dizionario features_dict, aggiunge il vettore di feature come una nuova
                # voce. Altrimenti, aggiunge il vettore di feature esistente alla lista corrispondente.
                if f not in features_dict:
                    features_dict[f] = [fr_vector]
                else:
                    features_dict[f].append(fr_vector)

    #relevant_features = []
    T_test_csv = ospj(args.current_expr_dir, '%01d_T_test_original_valid_data.csv' % (args.num_domains)) # Definisce il percorso del file CSV in cui saranno salvati i risultati dei T-test.

    # Apre il file CSV in modalità scrittura e crea un oggetto csv.writer. Scrive l'header del CSV con i nomi delle colonne:
    # feature_name, dom1, dom2 e t-test.
    with open(T_test_csv, "w", newline="") as t_test_csv:
        writer = csv.writer(t_test_csv)

        ### csv header ###
        writer.writerow(["feature_name", "dom1", "dom2", "t-test"])

        # Per ogni feature, confronta i domini in coppie. Usa la funzione stats.ttest_ind per eseguire un T-test a due campioni
        # su ogni coppia di vettori di feature. Scrive il risultato del test, con il nome della feature e i domini confrontati,
        # nel file CSV.
        for feature in features_dict:
            #print(len(features_dict[feature]))

            for i in range(len(features_dict[feature])):
                for j in range(i + 1, len(features_dict[feature])):
                    fr_dom_1 = features_dict[feature][i]
                    fr_dom_2 = features_dict[feature][j]

                    _, p_value = stats.ttest_ind(fr_dom_1, fr_dom_2, equal_var=False)
                    writer.writerow([feature, domains[i], domains[j], p_value])

# Questa funzione se non sbaglio NON è USATA #
def extract_date(date_str):
    parts = date_str.split('-')
    date_info = parts[0].split(':') + parts[1].split(':')
    return tuple(map(int, date_info)) # ritorna una tupla di interi che rappresentano l'anno, il mese, il giorno, ecc.

# Definisce una funzione che salva un dizionario JSON in un file
def save_json(json_file, filename):
    with open(filename, 'w') as f:
        json.dump(json_file, f, indent=4, sort_keys=False) # Il dizionario json_file viene scritto in filename con una formattazione
                                                           # leggibile (4 spazi di indentazione) senza ordinare le chiavi.


# Definisce una funzione che accetta una rete neurale network e il suo nome name. Calcola il numero totale di parametri nella rete
def print_network(network, name):
    num_params = 0
    for p in network.parameters():
        num_params += p.numel()
    # print(network)
    print("Number of parameters of %s: %i" % (name, num_params))

# Questa funzione inizializza i pesi dei moduli di rete neurale con la tecnica di inizializzazione He (Kaiming initialization),
# specifica per reti con ReLU come funzione di attivazione.
def he_init(module):
    if isinstance(module, nn.Conv2d): # Controlla se il modulo è una convoluzione 2D (nn.Conv2d)
        #print('Initializing')
        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu') # Inizializza i pesi del layer convoluzionale con una distribuzione normale seguendo
                                                                                   # l'inizializzazione di Kaiming/He, fan_in specifica che il numero di unità in ingresso
                                                                                   # verrà considerato nel calcolo della varianza.
        if module.bias is not None:
            nn.init.constant_(module.bias, 0) #Se il bias è presente nel layer, lo inizializza a zero.
    if isinstance(module, nn.Linear): # Controlla se il modulo è un layer fully connected (nn.Linear).
        #print('Initializing')
        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu') # Inizializza i pesi del layer fully connected nello stesso modo del layer convoluzionale
        if module.bias is not None:
            nn.init.constant_(module.bias, 0) # Se il bias è presente, lo inizializza a zero.

# Questa funzione denormalizza i dati
def denormalize(x, max_bound, min_bound, format='hu'): # funzione per denormalizzare il tensore x usando i valori di bound massimo e minimo.
    out = ((x+1) * (max_bound - min_bound)/2) + min_bound # denormalizzazione
    if format == 'image': # Se il formato è 'image', normalizza il tensore tra 0 e 1 (invece che tra min_bound e max_bound).
        out = (out - min_bound) / (max_bound - min_bound) #* 255 # porto tutti i valori tra zero e uno
    #out = (x + 1) / 2
    #return out.clamp_(0, 1)
    return out

# Questa funzione salva o restituisce immagini in un formato utilizzabile
def save_image(x, max_bound, min_bound, ncol, save=False, filename=None): # Il parametro x è il tensore dell'immagine, max_bound e min_bound sono i
                                                                          # limiti per la denormalizzazione, ncol rappresenta il numero di colonne nel grid delle immagini,
                                                                          # e save indica se salvare l'immagine o restituirla.
    x = denormalize(x, max_bound, min_bound, 'image') # Denormalizza il tensore immagine x chiamando la funzione denormalize
    if save == True:
        vutils.save_image(x.cpu(), filename, nrow=ncol, padding=0) # Se save è impostato a True, salva l'immagine in formato .png usando vutils.save_image.
    else:
        grid = vutils.make_grid(x.cpu(), ncol) # Altrimenti, crea un grid di immagini con vutils.make_grid.
        # Add 0.5 after unnormalizing to [0, 255] to round to the nearest integer
        img_np = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy() # Converte il grid delle immagini in un formato numpy: moltiplica i valori per
                                                                                                         # 255 (portando il range 0-1 a 0-255), arrotonda i valori con .add_(0.5),
                                                                                                         # li limita tra 0 e 255 con .clamp_(), e infine trasforma il tensore in un array numpy.
        #img = Image.fromarray(ndarr)
        return img_np # Restituisce l'immagine come array numpy.

# Questa funzione salva immagini in formato .tif
def save_tif(x, max_bound, min_bound, ncol, filename):
    x = denormalize(x, max_bound, min_bound)
    x_npy = x.cpu().detach().numpy()
    tifffile.imwrite(filename, x_npy)

# Questa funzione salva un grid di immagini con delle etichette (ticks).
def save_grid(images, ticks, rows, cols, filename, titles=None):
    if rows == 1 and cols == 1:
        fig, ax = plt.subplots(1,1, figsize=(15,10))
        plt.imshow(images)
        ax.xaxis.set_ticks_position('top')
        ticks_x_names = ticks[0]
        xlims = ax.get_xlim()
        if len(ticks) > 1:
            xtick_locations = np.linspace(xlims[0], xlims[1], ((len(ticks_x_names) + 1) * 2) + 1)
            #print("le locations di xtick sono:", xtick_locations)
            xtick_labels = ["", "", ""]
        else:
            xtick_locations = np.linspace(xlims[0], xlims[1], (len(ticks_x_names) * 2) + 1)
            xtick_labels = [""]
        for i in range(len(ticks_x_names)):
            xtick_labels += ["", ticks_x_names[i]]
        print("le xticks_labels sono:", xtick_labels)
        ax.set_xticks(xtick_locations)
        ax.set_xticklabels(xtick_labels, fontsize=8, rotation=45)
        ax.tick_params(axis='x', which='both', length=0)
        if len(ticks) > 1:
            ticks_y_names = ticks[1]
            ylims = ax.get_ylim()
            ytick_locations = np.linspace(ylims[0], ylims[1], ((len(ticks_y_names)+1) * 2) + 1)
            ytick_labels = []
            for j in range(len(ticks_y_names)):
                ytick_labels += ["", ticks_y_names[j]]
            ytick_labels += ["", "", ""]
            ax.set_yticks(ytick_locations)
            ax.set_yticklabels(ytick_labels, fontsize=8)
            ax.tick_params(axis='y', which='both', length=0)
        else:
            ax.set_yticks([])

    else:
        fig, axes = plt.subplots(rows, cols, figsize=(16,rows*8))
        if cols == 1:
            axes = np.array(axes).reshape(-1)

        for i, ax in enumerate(axes.flat):
            if i < images.shape[0]:
                ax.xaxis.set_ticks_position('top')
                ax.spines[['right', 'left', 'bottom']].set_visible(False)
                # ax.set_xticks([])
                ax.imshow(images[i])
                if len(ticks) > 1:
                    ticks_x_names = ticks[i]
                else:
                    ticks_x_names = ticks[0]
                xlims = sorted(ax.get_xlim())
                xtick_locations = np.linspace(xlims[0], xlims[1], (len(ticks_x_names) * 2) + 1)
                xtick_labels = [""]
                for j in range(len(ticks_x_names)):
                    xtick_labels += ["", ticks_x_names[j]]
                # xtick_labels += [""]
                ax.set_xticks(xtick_locations)
                ax.set_xticklabels(xtick_labels, fontsize=5, rotation=45)
                ax.tick_params(axis='x', which='both', length=0)
                ax.set_yticks([])
                if titles is not None:
                    #ax.set_title(titles[i])
                    ax.set_ylabel(titles[i], fontsize=10)
            else:
                ax.axis('off')

        plt.subplots_adjust(top=0.9, bottom=0.1, wspace=0.3, hspace=0.3)

    plt.tight_layout()
    fig.savefig(filename)
    plt.close(fig) # close the figure to release the memory


@torch.no_grad() # Disabilita il calcolo dei gradienti, utile per l'inferenza.
#def translate_and_reconstruct(nets, args, x_src, y_src, x_ref, y_ref, filename, domains):
def translate_and_reconstruct(nets, args, x_src, y_src, y_trg, z_trg, filename, domains):
    """
        Funzione che esegue la traduzione dell'immagine sorgente in un'immagine target
        e ricostruisce l'immagine sorgente dalla tradotta. Usa l'approcio LATENT-GUIDE
        y_src e y_trg dovrebbero essere due liste di interi con la stessa lunghezza (vd. def debug_image)
    """


    """domains = sort_domains_by_size(args.val_img_dir)
    domains = domains[:args.num_domains]
    domains.sort()"""

    # Crea due lista di nomi di domini sorgente (src_domains) e di domini target (trg_domains) utilizzando
    # gli indici y_src e y_trg.
    src_domains = []
    trg_domains = []
    for y_s in y_src:
        src_domains.append(domains[y_s])
    for y_r in y_trg:
        trg_domains.append(domains[y_r])

    # Crea una lista che descrive la traduzione da dominio sorgente a dominio target
    # per esempio: "Dom_Src --> Dom_Trg".
    translations_text = []
    for idx in range(len(src_domains)):
        translations_text.append(src_domains[idx] + " --> \n" + trg_domains[idx])
    """text_images = np.array([create_text_image(translation, x_src.shape[2], 50, 40) for translation in translations_text])
    text_images = torch.from_numpy(text_images).to(x_src.device)

    print("la shape di text_images è:", text_images.shape)
    print("la shape di x_src è:", x_src.shape)"""

    N, C, H, W = x_src.size() # Estrae le dimensioni batch, canali, altezza e larghezza dell'immagine sorgente.
    #s_ref = nets.style_encoder(x_ref, y_ref) NON si usa l'approcio REFERENCE- GUIDE
    s_trg = nets.mapping_network(z_trg, y_trg) # Genera uno stile target a partire dal vettore latente z_trg e il dominio target y_trg
    masks = nets.fan.get_heatmap(x_src) if args.w_hpf > 0 else None # Calcola una heatmap usando la rete FAN se l'argomento w_hpf è maggiore
                                                                    # di 0 (per stilizzare meglio le immagini).
    #x_fake = nets.generator(x_src, s_ref, masks=masks) NON si usa l'approcio REFERENCE-GUIDE
    x_fake = nets.generator(x_src, s_trg, masks=masks) # Genera l'immagine tradotta usando l'immagine sorgente x_src e lo stile target s_trg,
                                                       # con o senza maschere.
    s_src = nets.style_encoder(x_src, y_src) # Codifica lo stile sorgente dall'immagine originale.
    masks = nets.fan.get_heatmap(x_fake) if args.w_hpf > 0 else None
    x_rec = nets.generator(x_fake, s_src, masks=masks) # Ricrea l'immagine sorgente a partire dall'immagine tradotta x_fake e dallo stile sorgente s_src,
                                                       # per ottenere la ricostruzione x_rec.
    #x_concat = [x_src, x_ref, x_fake, x_rec]

    # Unisce l'immagine sorgente, quella tradotta e quella ricostruita lungo la dimensione batch.
    # Se prima avevi un batch con N immagini sorgenti, dopo la concatenazione avrai un batch di immagini con dimensione 3N:
    # - le prime N sono le immagini originali,
    # - le seconde N sono le immagini tradotte,
    # - le terze N sono le immagini ricostruite.
    x_concat = [x_src, x_fake, x_rec]
    x_concat = torch.cat(x_concat, dim=0)


    # La funzione save_image() prende il tensore delle immagini e lo salva su disco come un file immagine.
    # Generalmente, questa funzione riceve alcuni parametri chiave:
    # - Immagini concatenate (x_concat): Il tensore delle immagini da salvare (sorgente,tradotta,ricostruita)
    # - max_bound e min_bound: Sono valori che definiscono il range di normalizzazione dei pixel dell'immagine
    # - N: Il numero originale di immagini nel batch (prima della concatenazione). Questo parametro viene passato per
    #      aiutare a definire come disporre le immagini nell'output.
    img_concat = save_image(x_concat, args.max_bound, args.min_bound, N)

    #  Salva la griglia di immagini con le relative etichette (translations_text) sotto forma di un'immagine finale.
    table_imgs_list = img_concat # Qui la variabile img_concat, che contiene le immagini concatenate create precedentemente con save_image(), viene assegnata a table_imgs_list
    labels = [translations_text] # translations_text è una lista di stringhe, ciascuna delle quali rappresenta una traduzione da un dominio sorgente a un dominio target.
    save_grid(table_imgs_list, labels, 1, 1, filename, None) # rows e col: indicano l'organizzazione della griglia.
                                                                             # la griglia sarà costituita da una riga e una colonnna
    del x_concat # Elimina la variabile x_concat dalla memoria per liberare spazio nella GPU o nella memoria del sistema


@torch.no_grad()
def translate_using_latent(nets, args, x_src, y_src, y_trg_list, z_trg_list, filename, domains, edge_loss=None, filename_edge=None):
    """
        Traduce l'immagine sorgente usando un vettore latente per guidare la traduzione.
        Opzionalmente calcola anche la perdita sui bordi (edge loss).
    """

    # Estrae le dimensioni dell'immagine sorgente e la dimensione latente dal primo vettore in z_trg_list.
    N, C, H, W = x_src.size()
    latent_dim = z_trg_list[0].size(1) # Si ottiene anche la dimensione del vettore latente (latent_dim) dal primo elemento di z_trg_list
    #x_concat = [x_src]
    masks = nets.fan.get_heatmap(x_src) if args.w_hpf > 0 else None

    # Crea una lista di domini sorgenti.
    src_domains = []
    for y in y_src: # Per ogni etichetta y_src (che identifica il dominio sorgente per ogni immagine), viene recuperato il nome del dominio
                    # dalla lista domains e memorizzato nella lista src_domains
        src_domains.append(domains[y])

    """domains = sort_domains_by_size(args.val_img_dir)
    domains = domains[:args.num_domains]
    domains.sort()"""

    # Liste per salvare le immagini generate e le perdite di bordo.
    table_imgs_list = []
    table_imgs_edge_list = []
    # -------------------------------------------- #
    edge_loss_labels = []  # To store loss values
    # -------------------------------------------- #

    # Per ogni dominio target, genera immagini usando diversi vettori latenti z_trg
    for i, y_trg in enumerate(y_trg_list):

        ### y_trg has batch_size dimension --> the element repeated batch_size times is a single domain (one specific domain) ###

        """z_many = torch.randn(10000, latent_dim).to(x_src.device) # tensor of dimension (1000, 16) placed on the same device of x_src 
        y_many = torch.LongTensor(10000).to(x_src.device).fill_(y_trg[0]) # tensor of dimension (1000,) filled with the value of y_trg[0]
        s_many = nets.mapping_network(z_many, y_many)
        s_avg = torch.mean(s_many, dim=0, keepdim=True) # dimension = (1, 64) where 64 = style dimension
        s_avg = s_avg.repeat(N, 1) # dimension = (4, 64)"""

        # Creare immagini di testo inclinate
        """text_images = np.array([create_text_image(src_name, x_src.shape[2], 50, 40) for src_name in src_domains])
        text_images = torch.from_numpy(text_images).to(x_src.device)"""

        # Concatenazione delle immagini originali e tradotte
        x_concat = [x_src] # Inizializza la lista x_concat con l'immagine sorgente.
        x_concat_edge = []

        # Per ogni vettore latente z_trg (ogni possibile variazione stilistica), viene calcolato lo stile target s_trg
        # usando la mapping_network, e viene generata un'immagine tradotta x_fake usando il generatore nets.generator.
        for z_trg in z_trg_list:

            ### z_trg has (batch_size, latent_dim) dimension ###

            s_trg = nets.mapping_network(z_trg, y_trg)
            #s_trg = torch.lerp(s_avg, s_trg, psi) # linear interpolation
            x_fake = nets.generator(x_src, s_trg, masks=masks)
            x_concat += [x_fake] # Ogni immagine tradotta x_fake viene aggiunta a x_concat, quindi alla fine x_concat
                                 # conterrà l'immagine sorgente seguita da una serie di immagini tradotte in base a vari stili latenti.

            # Se viene passata una funzione edge_loss, calcola la perdita di bordo confrontando i canali di bordi tra
            # l'immagine sorgente e quella tradotta.
            if edge_loss is not None and not x_concat_edge:
                loss_edge_list = []
                x_fake_1_ch = x_fake[:, 1, :, :].unsqueeze(1)
                x_real_1_ch = x_src[:, 1, :, :].unsqueeze(1)
                laplacian_x_fake_all = torch.zeros_like(x_fake_1_ch)
                laplacian_x_real_all = torch.zeros_like(x_real_1_ch)
                # Applica il calcolo della perdita di bordo per ogni immagine nel batch e memorizza i risultati. I valori
                # della perdita di bordo vengono aggiunti alla lista edge_loss_labels
                for b in range(x_fake_1_ch.shape[0]):
                    loss_edge, laplacian_x, laplacian_y = edge_loss(x_real_1_ch[b].unsqueeze(0), x_fake_1_ch[b].unsqueeze(0))
                    loss_edge_list.append(loss_edge.item())
                    laplacian_x_real_all[b] = laplacian_x
                    laplacian_x_fake_all[b] = laplacian_y
                x_concat_edge += [laplacian_x_real_all]
                x_concat_edge += [laplacian_x_fake_all]
                # ---------------------------------------- #
                labels = [f"{src_domains[j]} \n {loss_edge_list[j]}" for j in range(len(loss_edge_list))]
                print(labels)
                edge_loss_labels.append(labels)
                # --------------------------------------- #

        # Concatenazione delle immagini lungo il batch
        x_concat = torch.cat(x_concat, dim=0)  # Tutte le immagini nella lista x_concat (l'immagine sorgente e tutte le varianti tradotte)
                                               # vengono concatenate lungo la dimensione del batch. Se hai un batch di 4 immagini sorgenti
                                               # e generi 2 immagini tradotte per ciascuna, il tensore finale avrà una dimensione (N*3, C, H, W),


        # Unisce e salva le immagini generate per ogni dominio target e vettore latente.
        img_concat = save_image(x_concat, args.max_bound, args.min_bound, N) # La funzione save_image() si occupa di trasformare il tensore x_concat in un formato immagine e salvarlo in img_concat
        table_imgs_list.append(img_concat)
        if edge_loss is not None:
            x_concat_edge = torch.cat(x_concat_edge, dim=0)
            img_concat_edge = save_image(x_concat_edge, args.max_bound, args.min_bound, N)
            table_imgs_edge_list.append(img_concat_edge)

    # Costruzione della griglia di immagini
    table_imgs_np = np.array(table_imgs_list) # array contentente tutte le immagini generate per ogni dominio e vettore latente
    #print("la shape di table_imgs_np nell'using_latent è:", table_imgs_np.shape)
    nrows = int(np.ceil(len(domains)/2)) # è il numero di righe nella griglia, calcolato come metà del numero totale di domini.
    labels = [src_domains] # contiene le etichette (in questo caso, i nomi dei domini sorgenti) che verranno applicate alla griglia.
    save_grid(table_imgs_np, labels, nrows, 2, filename, domains) # Salva la griglia delle immagini generate, suddivise per i vari domini.
                                                                       # La funzione save_grid() crea una griglia di immagini con nrows "righe" e 2 "colonne" e la salva con il nome filename.
    if edge_loss is not None:
        print(edge_loss_labels)
        table_imgs_edge_np = np.array(table_imgs_edge_list)
        #print("la shape di table_imgs_np nell'using_latent è:", table_imgs_np.shape)
        nrows = int(np.ceil(len(domains) / 2))

        """labels = [src_domains]
        save_grid(table_imgs_edge_np, labels, nrows, 2, filename_edge, domains)"""

        # ---------------------------------------------------------------------------------------------------- #
        # Combine src_domains with corresponding loss_edge values for labels
        save_grid(table_imgs_edge_np, edge_loss_labels, nrows, 2, filename_edge, domains)
        # ---------------------------------------------------------------------------------------------------- #


@torch.no_grad()

def translate_using_reference(nets, args, x_src, y_src, x_ref, y_ref, filename, domains):

    """Questa funzione, translate_using_reference, serve a generare immagini tradotte basate su un'immagine di riferimento.
       Qui non viene usato un vettore latente come guida, ma direttamente lo stile estratto dall'immagine di riferimento."""

    """domains = sort_domains_by_size(args.val_img_dir)
    domains = domains[:args.num_domains]
    domains.sort()"""

    src_domains = []
    for y_s in y_src:
        src_domains.append(domains[y_s]) # Questa lista memorizza i nomi dei domini sorgenti, in base ai valori in y_src,
                                         # che identificano il dominio di ogni immagine sorgente.

    trg_domains = []
    for y_r in y_ref:
        trg_domains.append(domains[y_r]) # Questa lista memorizza i nomi dei domini target, in base ai valori in y_ref,
                                         # che identificano il dominio di ogni immagine di riferimento.

    """text_images_src = np.array([create_text_image(src_name, x_src.shape[2], 50, 40) for src_name in src_domains])
    text_images_src = torch.from_numpy(text_images_src).to(x_src.device)
    text_images_trg = np.array([create_text_image(trg_name, x_ref.shape[2], 50, 40) for trg_name in trg_domains])
    text_images_trg = torch.from_numpy(text_images_trg).to(x_src.device)"""

    N, C, H, W = x_src.size()
    wb = torch.ones(1, C, H, W).to(x_src.device) # Si crea un "white block" (wb), ovvero un’immagine bianca con le stesse
                                                 # dimensioni di un’immagine nel batch. Questo verrà posizionato in alto
                                                 # a sinistra nella griglia finale come "placeholder".
    x_src_with_wb = torch.cat([wb, x_src], dim=0) # Le immagini sorgenti vengono concatenate al "white block" e salvate in x_src_with_wb.

    masks = nets.fan.get_heatmap(x_src) if args.w_hpf > 0 else None

    #... Reference style ...#
    s_ref = nets.style_encoder(x_ref, y_ref) # dimension = (batch_size, 64)

    
    s_ref_list = s_ref.unsqueeze(1).repeat(1, N, 1) # Questo vettore di stile viene ripetuto per essere concatenato al batch di immagini sorgenti
                                                    # (N) in modo che ogni immagine sorgente venga abbinata a uno stile di riferimento.

    x_concat = [x_src_with_wb] # La lista x_concat inizia con le immagini sorgenti concatenate al "white block" (x_src_with_wb).
    
    ### for batch_size time ###
    # Per ogni stile di riferimento s_ref, si genera un'immagine tradotta x_fake usando il generatore (nets.generator)
    # Le immagini tradotte x_fake vengono concatenate all'immagine di riferimento corrispondente (x_ref[i:i+1]),
    # creando una lista di immagini che contengono:
    # - L'immagine di riferimento.
    # - Le immagini sorgenti tradotte secondo quello stile.
    # Questa nuova immagine concatenata x_fake_with_ref viene aggiunta a x_concat.
    for i, s_ref in enumerate(s_ref_list):
        x_fake = nets.generator(x_src, s_ref, masks=masks)
        x_fake_with_ref = torch.cat([x_ref[i:i+1], x_fake], dim=0)
        x_concat += [x_fake_with_ref]

    # Concatenazione finale e salvataggio
    x_concat = torch.cat(x_concat, dim=0) # Tutte le immagini nella lista x_concat vengono concatenate lungo la dimensione del batch (dim=0).
                                          # Dopo questo passo, x_concat avrà una dimensione (N+1, C, H, W), dove N+1 è dato dalle immagini sorgenti e dal "white block".
    img_concat = save_image(x_concat, args.max_bound, args.min_bound, N+1) # Le immagini concatenate vengono trasformate e salvate tramite save_image() nella variabile img_concat.
    table_imgs_list = img_concat
    labels = [src_domains, trg_domains]
    save_grid(table_imgs_list, labels, 1, 1, filename, None) # la griglia finale di immagini viene creata e salvata con save_grid(), utilizzando le etichette di dominio sorgente (src_domains) e target (trg_domains).
    del x_concat


@torch.no_grad() # disabilita il calcolo dei gradienti
def debug_image(nets, args, edge_loss, inputs, step, domains):

    # estrazione delle immagini e dei domini
    x_src, y_src = inputs.x_src, inputs.y_src
    x_ref, y_ref = inputs.x_ref, inputs.y_ref

    device = inputs.x_src.device # Determina su quale dispositivo (CPU o GPU) si trovano le immagini sorgente.
    N = inputs.x_src.size(0) #  ottiene il numero di campioni nel batch di dati sorgente

    torch.manual_seed(42)

    #...Translate and reconstruct (latent-guided) ...#
    filename = ospj(args.sample_dir, '%06d_cycle_consistency.jpg' % (step)) # Definisce il nome del file per salvare le immagini ricostruite durante il ciclo di consistenza (reference-guided).
    #translate_and_reconstruct(nets, args, x_src, y_src, x_ref, y_ref, filename, domains)
    y_trg = torch.randint(low=0, high=args.num_domains-1, size=(args.val_batch_size,)).to(device) #  Genera casualmente numeri interi che rappresenteranno i domini target (y_trg) dalla distribuzione discreta tra 0 e args.num_domains-1.
    z_trg = torch.randn(1, args.latent_dim).repeat(N, 1).to(device) #  Crea vettori latenti casuali (z_trg) di dimensione args.latent_dim ripetuti per ogni campione nel batch.
    translate_and_reconstruct(nets, args, x_src, y_src, y_trg, z_trg, filename, domains)  # Chiama la funzione translate_and_reconstruct che si occupa di tradurre le immagini da uno stile (dominio) all'altro e di ricostruirle
                                                                                          # Viene passato il modello, i dati e il nome del file per salvare il risultato.

    #... Traslate using latent ...#
    y_trg_list = [torch.tensor(y).repeat(N).to(device)
                  for y in range(min(args.num_domains, 7))] # dimension = (num_domains, batch_size)
                                                            # Crea una lista di domini target (y_trg_list), ripetendo ciascun dominio per il batch.
                                                            # La lista contiene al massimo 7 domini.
                                                            # range(min(args.num_domains, 7))-->  Questa parte genera un intervallo di numeri da 0 a min(args.num_domains, 7). In questo caso, args.num_domains è 2, quindi range(2) produrrà [0, 1].
                                                            # torch.tensor(y).repeat(N) --> Per ogni y nell'intervallo, viene creato un tensore con il valore y (0 o 1) e viene ripetuto N volte. Questo significa che otterrai un tensore che contiene y ripetuto N volte.
                                                            # .to(device) -->  Infine, il tensore viene spostato sul dispositivo specificato (GPU o CPU).
                                                            # y_trg_list= [tensor([0,0,0,0,0,0,0,0]), tensor([1,1,1,1,1,1,1,1])]
    z_trg_list = torch.randn(args.num_outs_per_domain, 1, args.latent_dim).repeat(1, N, 1).to(device) # dimension = (10,4,16)
                                                                                                      # Genera una lista di vettori latenti casuali con dimensione (10,4,16) dove 10 è il numero di immagini generate per dominio, 4 è il batch size,
                                                                                                      # e 16 è la dimensione latente.

    # Definisce i nomi dei file per salvare le immagini sintetizzate utilizzando i vettori latenti e, se presente, le immagini edge-based per l'analisi dei bordi.
    filename = ospj(args.sample_dir, '%06d_latent.jpg' % (step))
    #if args.edge_loss:
    filename_edge = ospj(args.edge_imgs_dir, '%06d_latent.jpg' % (step))

    # Chiama la funzione translate_using_latent che traduce le immagini in diversi stili usando i vettori latenti generati. Se l'edge loss è fornita, salva anche un'immagine
    # che visualizza le differenze nei bordi.
    translate_using_latent(nets, args, x_src, y_src, y_trg_list, z_trg_list, filename, domains, edge_loss, filename_edge)
    #translate_using_latent(nets, args, x_src, y_src, y_trg_list, z_trg_list, filename, domains)

    #... Translate using reference ...#
    # Definisce il nome del file per salvare le immagini sintetizzate utilizzando un'immagine di riferimento e chiama la funzione translate_using_reference, che genera
    # nuove immagini basate sulle immagini di riferimento.
    filename = ospj(args.sample_dir, '%06d_reference.jpg' % (step))
    translate_using_reference(nets, args, x_src, y_src, x_ref, y_ref, filename, domains)


# ======================= #
# Video-related functions #
# ======================= #


def sigmoid(x, w=1):
    return 1. / (1 + np.exp(-w * x))


def get_alphas(start=-5, end=5, step=0.5, len_tail=10):
    return [0] + [sigmoid(alpha) for alpha in np.arange(start, end, step)] + [1] * len_tail


def interpolate(nets, args, x_src, s_prev, s_next):
    ''' returns T x C x H x W '''
    B = x_src.size(0)
    frames = []
    masks = nets.fan.get_heatmap(x_src) if args.w_hpf > 0 else None
    alphas = get_alphas()

    for alpha in alphas:
        s_ref = torch.lerp(s_prev, s_next, alpha)
        x_fake = nets.generator(x_src, s_ref, masks=masks)
        entries = torch.cat([x_src.cpu(), x_fake.cpu()], dim=2)
        frame = torchvision.utils.make_grid(entries, nrow=B, padding=0, pad_value=-1).unsqueeze(0)
        frames.append(frame)
    frames = torch.cat(frames)
    return frames


def slide(entries, margin=32):
    """Returns a sliding reference window.
    Args:
        entries: a list containing two reference images, x_prev and x_next, 
                 both of which has a shape (1, 3, 256, 256)
    Returns:
        canvas: output slide of shape (num_frames, 3, 256*2, 256+margin)
    """
    _, C, H, W = entries[0].shape
    alphas = get_alphas()
    T = len(alphas) # number of frames

    canvas = - torch.ones((T, C, H*2, W + margin))
    merged = torch.cat(entries, dim=2)  # (1, 3, 512, 256)
    for t, alpha in enumerate(alphas):
        top = int(H * (1 - alpha))  # top, bottom for canvas
        bottom = H * 2
        m_top = 0  # top, bottom for merged
        m_bottom = 2 * H - top
        canvas[t, :, top:bottom, :W] = merged[:, :, m_top:m_bottom, :]
    return canvas


@torch.no_grad()
def video_ref(nets, args, x_src, x_ref, y_ref, fname):
    video = []
    s_ref = nets.style_encoder(x_ref, y_ref)
    s_prev = None
    for data_next in tqdm(zip(x_ref, y_ref, s_ref), 'video_ref', len(x_ref)):
        x_next, y_next, s_next = [d.unsqueeze(0) for d in data_next]
        if s_prev is None:
            x_prev, y_prev, s_prev = x_next, y_next, s_next
            continue
        if y_prev != y_next:
            x_prev, y_prev, s_prev = x_next, y_next, s_next
            continue

        interpolated = interpolate(nets, args, x_src, s_prev, s_next)
        entries = [x_prev, x_next]
        slided = slide(entries)  # (T, C, 256*2, 256)
        frames = torch.cat([slided, interpolated], dim=3).cpu()  # (T, C, 256*2, 256*(batch+1))
        video.append(frames)
        x_prev, y_prev, s_prev = x_next, y_next, s_next

    # append last frame 10 time
    for _ in range(10):
        video.append(frames[-1:])
    video = tensor2ndarray255(torch.cat(video))
    save_video(fname, video)


@torch.no_grad()
def video_latent(nets, args, x_src, y_list, z_list, psi, fname):
    latent_dim = z_list[0].size(1)
    s_list = []
    for i, y_trg in enumerate(y_list):
        z_many = torch.randn(10000, latent_dim).to(x_src.device)
        y_many = torch.LongTensor(10000).to(x_src.device).fill_(y_trg[0])
        s_many = nets.mapping_network(z_many, y_many)
        s_avg = torch.mean(s_many, dim=0, keepdim=True)
        s_avg = s_avg.repeat(x_src.size(0), 1)

        for z_trg in z_list:
            s_trg = nets.mapping_network(z_trg, y_trg)
            s_trg = torch.lerp(s_avg, s_trg, psi)
            s_list.append(s_trg)

    s_prev = None
    video = []
    # fetch reference images
    for idx_ref, s_next in enumerate(tqdm(s_list, 'video_latent', len(s_list))):
        if s_prev is None:
            s_prev = s_next
            continue
        if idx_ref % len(z_list) == 0:
            s_prev = s_next
            continue
        frames = interpolate(nets, args, x_src, s_prev, s_next).cpu()
        video.append(frames)
        s_prev = s_next
    for _ in range(10):
        video.append(frames[-1:])
    video = tensor2ndarray255(torch.cat(video))
    save_video(fname, video)


def save_video(fname, images, output_fps=30, vcodec='libx264', filters=''):
    assert isinstance(images, np.ndarray), "images should be np.array: NHWC"
    num_frames, height, width, channels = images.shape
    stream = ffmpeg.input('pipe:', format='rawvideo', 
                          pix_fmt='rgb24', s='{}x{}'.format(width, height))
    stream = ffmpeg.filter(stream, 'setpts', '2*PTS')  # 2*PTS is for slower playback
    stream = ffmpeg.output(stream, fname, pix_fmt='yuv420p', vcodec=vcodec, r=output_fps)
    stream = ffmpeg.overwrite_output(stream)
    process = ffmpeg.run_async(stream, pipe_stdin=True)
    for frame in tqdm(images, desc='writing video to %s' % fname):
        process.stdin.write(frame.astype(np.uint8).tobytes())
    process.stdin.close()
    process.wait()


def tensor2ndarray255(images):
    images = torch.clamp(images * 0.5 + 0.5, 0, 1)
    return images.cpu().numpy().transpose(0, 2, 3, 1) * 255