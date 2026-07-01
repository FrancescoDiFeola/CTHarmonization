"""
StarGAN v2
Copyright (c) 2020-present NAVER Corp.

This work is licensed under the Creative Commons Attribution-NonCommercial
4.0 International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-nc/4.0/ or send a letter to
Creative Commons, PO Box 1866, Mountain View, CA 94042, USA.
"""

from pathlib import Path
from itertools import chain
import os
import random

from munch import Munch
from PIL import Image
import numpy as np
import tifffile

import torch
from torch.utils import data
from torch.utils.data.sampler import WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder

import pydicom
from  scipy.ndimage import zoom , rotate

# from core import utils # per implementare lo step di preprocessing
from core import utils as utils

# Funzione che restituisce i percorsi dei file che hanno estensione .dcm, .png, o .tif, all'interno di una cartella e
# delle sue sottocartelle.
def listdir(folder_name):
    dicom_files_paths = list(chain(*[list(Path(folder_name).    rglob('*.' + ext))
                                    for ext in ['dcm', 'png', 'tif']]))
    return dicom_files_paths


class DefaultDataset(data.Dataset):
    def __init__(self, root, lung_coords, ref_dims, min_bound, max_bound, img_size, transform=None): # root: cartella radice contenente i file di immagine
                                                                                                     # lung_cords, ref_dims: coordinate dei polmoni e dimensioni di riferimento per ritagliare le immagini
                                                                                                     # min_bound, max_bound: limiti per la normalizzazione dei valori dei pixel
                                                                                                     # img_size: dimensione dell'immagine
                                                                                                     # transform: trasformazioni da applicare all'immagine
        self.samples_paths = listdir(root)
        self.samples_paths.sort()
        self.transform = transform
        self.targets = None
        self.lung_coords = lung_coords
        self.ref_dims = ref_dims
        self.min_bound = min_bound
        self.max_bound = max_bound
        self.img_size = img_size

    def __getitem__(self, index): # funzione che restituisce un campione di dati in corrispondenza di un determinato indice
        f_path = self.samples_paths[index] # a single dicom file, percorso del file relativo all'indice index.
        extension = f_path.suffix # estensione del file

        if extension == '.dcm':

            # read dicom file
            dcm_read = pydicom.dcmread(f_path)

            image = dcm_read.pixel_array # take the pixels array (image): prende l'immagine come array di pixel
            image = transofrm_image(dcm_read, image, self.lung_coords, self.ref_dims) # funzione che applica delle trasformazioni all'immagine
            image = 2*((image - self.min_bound) / (self.max_bound - self.min_bound))-1 # normalizzazione dell'immagine

            if self.transform is not None: # se vengono indicate altre trasformazioni
                image = self.transform(image) # tali trasformazioni vengono applicate all'immagine

            image = torch.tensor(image, dtype=torch.float32) # l'immagine viene convertita in tensore
            image = image.unsqueeze(dim=0) # viene aggiunta una dimensione (canale di profondità)
            #T = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC)
            ## ???
            if self.transform is not None:
                image = self.transform(image)
            ###
            image = torch.cat([image,image,image],dim=0) # Poiché le immagini DICOM sono in scala di grigi (1 canale),
                                                         # la funzione torch.cat duplica l'immagine su tre canali per
                                                         # simulare immagini RGB.
            patientID = dcm_read.PatientID
            #print(image.shape)
        else: # se l'immagine non è DICOM
            image = tifffile.imread(f_path) # viene letta l'immagine come TIFF
            image = 2 * ((image - self.min_bound) / (self.max_bound - self.min_bound)) - 1 # normalizzazione

            image = torch.tensor(image, dtype=torch.float32) # coversione dell'immagine in tensore
            patientID = os.path.basename(f_path)
            #image = image.unsqueeze(dim=0)
            #image = torch.cat([image,image,image],dim=0)

        return image , patientID

    def __len__(self): # restituisce la lunghezza del dataset (numero di immagini)
        return len(self.samples_paths)

class SourceDataset(data.Dataset):
    def __init__(self, root, lung_coords, ref_dims, min_bound, max_bound, domains, transform=None):
        self.domains = domains # domains è la lista definita nel main
        # Ottiene i percorsi dei file DICOM e i target (lista di etichette rappresentanti il dominio dei file dicom) chiamando _make_dataset().
        self.samples_paths, self.targets = self._make_dataset(root)
        self.transform = transform
        self.lung_coords = lung_coords
        self.ref_dims = ref_dims
        self.min_bound = min_bound
        self.max_bound = max_bound

    def _make_dataset(self, root): # crea il dataset estraendo i percorsi dei file DICOM dalle cartelle
        """domains = utils.sort_domains_by_size(root)
        domains = domains[:self.num_domains]
        print("i domini sono i seguenti:", domains)"""
        #domains = os.listdir(root)
        #print(domains)
        dcm_file_names, labels = [], []
        for idx, domain in enumerate(self.domains):
            # per ogni dominio, ottiene il percorso della cartella corrispondente
            class_dir = os.path.join(root, domain)
            #print(class_dir)

            # Elenca i percorsi di tutti i file DICOM all'interno della cartella del dominio.
            cls_dicom_file_names = listdir(class_dir)
            #print(len(cls_dicom_file_names))

            # Aggiunge i nomi dei file DICOM alla lista.
            dcm_file_names += cls_dicom_file_names

            # Crea una lista di etichette (indice del dominio) per ogni file DICOM.
            labels += [idx] * len(cls_dicom_file_names)
        return dcm_file_names, labels # dcm_file_names: lista di nomi di file dicom
                                      # labels: lista di etichette rappresentanti il dominio di appartenenza dei corrisponenti file dicom

    def __getitem__(self, index):
        # Estrae il percorso del file DICOM e l'etichetta in base all'indice.
        f_dcm_path = self.samples_paths[index] # singolo file dicom
        label = self.targets[index] # dominio di appartenenza del corrispondente file dicom

        # read dicom file dal percorso specificato
        dcm_read = pydicom.dcmread(f_dcm_path)

        image = dcm_read.pixel_array  # Estrae l'array di pixel dall'immagine DICOM.
        image = transofrm_image(dcm_read,image,self.lung_coords,self.ref_dims)  # Trasforma l'immagine usando le coordinate del polmone e le dimensioni di riferimento.
        image = 2 * ((image - self.min_bound) / (self.max_bound - self.min_bound)) - 1 # normalizzazione
        
        image = torch.tensor(image, dtype=torch.float32) # conversione dell'immagine in tensore
        
        image = image.unsqueeze(dim=0) # aggiunge una dimensione al tensore (canale di profondità)
        #T = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC)
        if self.transform is not None: # se vengono specificate altre trasformazioni
            image = self.transform(image) # vengono applicate
        image = torch.cat([image,image,image],dim=0) # Duplica l'immagine lungo i canali per creare un'immagine RGB (3 canali).
        #print(image.shape)
        
        #print("la shape nel dataloader è:", image.shape)
        
        return image, label # restituisce l'immagine e la label (dominio) corrispondente

    def __len__(self):
        return len(self.targets)


class ReferenceDataset(data.Dataset):
    def __init__(self, root, lung_coords, ref_dims, min_bound, max_bound, domains, transform=None):
        self.domains = domains
        # Ottiene i percorsi dei file DICOM e i target chiamando _make_dataset().
        self.samples_paths, self.targets = self._make_dataset(root)
        self.transform = transform
        self.lung_coords = lung_coords
        self.ref_dims = ref_dims
        self.min_bound = min_bound
        self.max_bound = max_bound

    def _make_dataset(self, root):
        """domains = utils.sort_domains_by_size(root)
        domains = domains[:self.num_domains]
        print(domains)"""
        #domains = os.listdir(root)
        dcm_file_names, dcm_file_names_2, labels = [], [], []
        for idx, domain in enumerate(self.domains):
            class_dir = os.path.join(root, domain) # Per ogni dominio, ottiene il percorso della cartella corrispondente.
            cls_dicom_file_names = listdir(class_dir) # Elenca tutti i file DICOM all'interno della cartella del dominio.
            dcm_file_names += cls_dicom_file_names # Aggiunge i nomi dei file DICOM alla lista.
            dcm_file_names_2 += random.sample(cls_dicom_file_names, len(cls_dicom_file_names)) # Aggiunge una seconda lista di nomi di file DICOM scelta casualmente dalla lista originale.
            labels += [idx] * len(cls_dicom_file_names) # Crea una lista di etichette (indice del dominio) per ogni file DICOM.
        return list(zip(dcm_file_names, dcm_file_names_2)), labels # Restituisce una lista di tuple contenenti le coppie di percorsi dei file DICOM e le etichette.

    def __getitem__(self, index):
        # Estrae i percorsi dei due file DICOM e l'etichetta in base all'indice.
        f_dcm_path, f_dcm_2_path = self.samples_paths[index]
        label = self.targets[index]

        # read dicom file
        dcm_read = pydicom.dcmread(f_dcm_path)
        dcm_2_read = pydicom.dcmread(f_dcm_2_path)

        # estrae gli array di pixel dai due file DICOM
        image1 = dcm_read.pixel_array
        image2 = dcm_2_read.pixel_array

        # Trasforma le immagini usando le coordinate del polmone e le dimensioni di riferimento.
        image1 = transofrm_image(dcm_read,image1,self.lung_coords,self.ref_dims)
        image2 = transofrm_image(dcm_2_read,image2,self.lung_coords,self.ref_dims)

        # Normalizzazione
        image1 = 2 * ((image1 - self.min_bound) / (self.max_bound - self.min_bound)) - 1
        image2 = 2 * ((image2 - self.min_bound) / (self.max_bound - self.min_bound)) - 1

        # Converte le immagini in tensori PyTorch.
        image1 = torch.tensor(image1, dtype=torch.float32)
        image2 = torch.tensor(image2, dtype=torch.float32)

        #T = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC)
        # Aggiunge una dimensione ai tensori (canale di profondità).
        image1 = image1.unsqueeze(dim=0)
        image2 = image2.unsqueeze(dim=0)

        # Se è stata passata una trasformazione, la applica alle immagini.
        if self.transform is not None:
            image1 = self.transform(image1)
            image2 = self.transform(image2)
        #print(image1.shape)

        # Duplica le immagini lungo i canali per creare immagini RGB (3 canali).
        image1 = torch.cat([image1, image1, image1], dim=0)
        image2 = torch.cat([image2,image2,image2],dim=0)
        #print(image2.shape)
        
        return image1, image2, label

    def __len__(self):
        return len(self.targets)


# Questa funzione bilancia il campionamento delle immagini durante il training in base alla distribuzione delle etichette (dominio)
# assegnando pesi inversamente proporzionali alla frequenza di ciascuna etichetta.
# Se una classe ha pochi campioni, essi avranno un peso maggiore, rendendo più probabile che vengano selezionati durante il training.
def _make_balanced_sampler(labels):
    class_counts = np.bincount(labels)  # Conta il numero di occorrenze per ogni etichetta (dominio)
                                        # np.bincount(labels) restituisce un array dove ogni elemento rappresenta il numero di
                                        # campioni presenti per quella particolare etichetta.
    class_weights = 1. / class_counts   # Calcola i pesi inversi delle classi per bilanciare le classi
                                        # Il peso assegnato a ciascuna etichetta è inversamente proporzionale alla frequenza delle immagini
                                        # di quella classe. Quindi, se una classe ha meno campioni, riceve un peso maggiore.
    weights = class_weights[labels]     # Assegna a ciascuna immagine il peso corrispondente alla sua etichetta (dominio)
    return WeightedRandomSampler(weights, len(weights)) # Questa riga crea un WeightedRandomSampler che seleziona in modo casuale i campioni per il batch di training,
                                                        # ma tiene conto dei pesi calcolati.
                                                        # Campioni con pesi più alti (quelli delle classi meno frequenti) hanno una probabilità maggiore di essere
                                                        # selezionati rispetto a quelli con pesi più bassi.


# Questa funzione ritaglia un'immagine in base alle coordinate fornite, assicurandosi che l'immagine finale sia quadrata
# e centrata.
def cut_image(image, coords, ref_dims, scale_factor):
    # Estrazione delle dimensioni dell'immagine e di riferimento
    img_width = image.shape[0]
    img_height = image.shape[1]
    ref_width = int(int(ref_dims['x']) * ref_dims['scale_factor_x'])
    ref_height = int(int(ref_dims['y']) * ref_dims['scale_factor_y'])
    
    # we must have square (width and height must be the same): aggiustamento delle dimensioni per garantire una forma quadrata
    if ref_width > ref_height:
        ref_height = ref_width
    elif ref_height > ref_width:
        ref_width = ref_height
    
    ### STARTING AND ENDING POINT OF X-AXIS (LENGTH OF THE LUNG) ###
    # Calcolo delle coordinate iniziali e finali sull'asse X e Y
    start_x = int(int(coords[0]) * scale_factor[0])
    end_x = int(int(coords[2]) * scale_factor[0])

    dim_x = (end_x - start_x) + 1

    # Allineamento della dimensione X all'immagine di riferimento
    if dim_x != ref_width:
        # Aggiustamento della differenza tra le dimensioni attuali e quelle di riferimento
        diff_width = ref_width - dim_x
        #print("diff_width:", diff_width)
        half_diff_width = diff_width // 2 
        #print("half_diff_width:", half_diff_width)
        int_or_not_w = diff_width % 2

        # Condizioni per correggere i margini a sinistra e destra
        if int_or_not_w == 0:
            new_start_x = start_x - half_diff_width

            # Condizione per evitare indici negativi o fuori limite
            if new_start_x < 0:
                start_x = 0
                end_x = end_x + half_diff_width + abs(new_start_x)
            else:
                new_end_x = end_x + half_diff_width
                if new_end_x >= img_width:
                    surplus_x = new_end_x - (img_width - 1)
                    start_x = new_start_x - surplus_x
                    end_x = img_width - 1
                else:
                    start_x = new_start_x
                    end_x = new_end_x
        else:
            new_start_x = start_x - (half_diff_width + 1)

            # Simili controlli per l'asse Y
            if new_start_x < 0:
                start_x = 0
                end_x = end_x + half_diff_width + abs(new_start_x)
            else:
                new_end_x = end_x + half_diff_width
                if new_end_x >= img_width:
                    surplus_x = new_end_x - (img_width - 1)
                    start_x = new_start_x - surplus_x
                    end_x = img_width - 1
                else:
                    start_x = new_start_x
                    end_x = new_end_x
    
    
    ### STARTING AND ENDING POJNT OF Y-AXIS (HEIGHT OF THE LUNG) ###
    # Simile logica per le coordinate Y
    start_y = int(int(coords[1]) * scale_factor[1])
    end_y = int(int(coords[3]) * scale_factor[1])
    
    dim_y = (end_y - start_y) + 1
    
    if dim_y != ref_height:
        diff_heights = ref_height - dim_y
        half_diff_heights = diff_heights // 2 
        int_or_not_h = diff_heights % 2
        # Simile correzione dei margini per Y
        if int_or_not_h == 0:
            new_start_y = start_y - half_diff_heights
            if new_start_y < 0:
                start_y = 0
                end_y = end_y + half_diff_heights + abs(new_start_y)
            else:
                new_end_y = end_y + half_diff_heights
                if new_end_y >= img_height:
                    surplus_y = new_end_y - (img_height - 1)
                    start_y = new_start_y - surplus_y
                    end_y = img_height - 1
                else:
                    start_y = new_start_y
                    end_y = new_end_y
        else:
            new_start_y = start_y - (half_diff_heights + 1)
            if new_start_y < 0:
                start_y = 0
                end_y = end_y + half_diff_heights + abs(new_start_y)
            else:
                new_end_y = end_y + half_diff_heights
                if new_end_y >= img_height:
                    surplus_y = new_end_y - (img_height - 1)
                    start_y = new_start_y - surplus_y
                    end_y = img_height - 1
                else:
                    start_y = new_start_y
                    end_y = new_end_y
    
    ### CROP IMAGE ###
    # Crea l'immagine ritagliata centrata
    sub_array = image[start_x:end_x, start_y:end_y]
    crop_img = np.full((ref_height, ref_width), -1024)
    # ----------------------------------------------------------------------- #
    """crop_img = np.zeros((ref_height, ref_width), dtype=sub_array.dtype)"""
    # ----------------------------------------------------------------------- #
    insert_start_row = (crop_img.shape[0] - sub_array.shape[0]) // 2
    insert_start_col = (crop_img.shape[1] - sub_array.shape[1]) // 2

    # Inserire il sub_array nell'array grande
    crop_img[insert_start_row:insert_start_row + sub_array.shape[0],
    insert_start_col:insert_start_col + sub_array.shape[1]] = sub_array
    
    return crop_img

# Questa funzione trasforma una slice DICOM in immagine CT, convertendo i valori in unità di Hounsfield (HU) e
# ridimensionandola.
# 1. Conversione in Hounsfield Units (HU): I pixel dell'immagine vengono convertiti in unità di Hounsfield usando i parametri RescaleSlope e RescaleIntercept dal file DICOM.
# 2. Resampling: L'immagine viene ridimensionata per avere una risoluzione spaziale uniforme di 1x1 mm per pixel.
# 3. Crop: L'immagine viene tagliata utilizzando le coordinate specifiche del paziente per isolare la regione di interesse.
# 4. Output finale: La regione ritagliata viene centrata in un'immagine di dimensione 512x512, con valori di background impostati a -1024.
def transofrm_image(dcm_slice, image, coords, reference_dims):

    image = image.astype(np.int16)  # Converte l'immagine in tipo int16 (che supporta valori negativi)
    image[image == -2000] = 0 # Sostituisce tutti i valori uguali a -2000 (valori tipici per l'aria nei CT scan) con 0

    # Estrae i parametri di RescaleIntercept e RescaleSlope dalla slice DICOM per la conversione in HU
    intercept = dcm_slice.RescaleIntercept
    slope = dcm_slice.RescaleSlope

    # Se il RescaleSlope non è uguale a 1, applica una correzione sui valori dell'immagine moltiplicando per lo slope
    if slope != 1:
        image = slope * image.astype(np.float64)
        image = image.astype(np.int16)

    # Aggiunge il RescaleIntercept per completare la conversione in HU
    image += np.int16(intercept)

    # Converte di nuovo l'immagine in un array NumPy di tipo int16 per assicurarsi che tutti i dati siano coerenti
    image = np.array(image, dtype=np.int16)

    # Esegue il resampling dell'immagine per normalizzare la risoluzione spaziale a 1x1 mm per pixel
    new_spacing = [1.0, 1.0] # Nuova spaziatura desiderata (1mm x 1mm di risoluzione)
    new_spacing = np.array(new_spacing) # Converte in array NumPy per i calcoli successivi

    # Estrae la spaziatura attuale dei pixel dalla slice DICOM (ogni pixel rappresenta una certa distanza)
    spacing = []
    for num in dcm_slice.PixelSpacing:
        fnum = float(num)
        spacing.append(fnum)

    spacing = np.array(spacing) # Converte la lista di spaziatura in un array NumPy per facilitare i calcoli
    resize_factor = spacing / new_spacing # Calcola il fattore di ridimensionamento (resize_factor) come rapporto tra la spaziatura attuale e quella nuova
    new_real_shape = image.shape * resize_factor # Calcola le nuove dimensioni reali dell'immagine dopo il ridimensionamento
    new_shape = np.round(new_real_shape) # Arrotonda le dimensioni calcolate per ottenere dimensioni intere
    real_resize_factor = new_shape / image.shape # Calcola il fattore di ridimensionamento reale basato sulle nuove dimensioni e quelle originali
    new_spacing = spacing / real_resize_factor # Calcola la nuova spaziatura dei pixel dopo il ridimensionamento (opzionale per ulteriori analisi)
    image_resampled = zoom(image, real_resize_factor, mode='nearest') # Ridimensiona l'immagine usando il fattore di ridimensionamento, con interpolazione di tipo 'nearest'
    patientID = dcm_slice.PatientID
    coords_patient = coords[patientID] # Recupera le coordinate del polmone (o della regione di interesse) del paziente usando l'ID del paziente

    # Ritaglia l'immagine e posiziona al centro in un array 512x512
    image_crop = cut_image(image_resampled, coords_patient, reference_dims, real_resize_factor) # Taglia (crop) l'immagine resampled usando le coordinate del paziente e le dimensioni di riferimento
    outer_shape = (512,512) # Definisce la forma esterna (512x512 pixel) dell'immagine finale da generare
    inner_shape = image_crop.shape # Ottiene la forma dell'immagine tagliata (cropped) per calcolare dove inserirla
    outer_array = np.full(outer_shape,-1024) # Crea un array di dimensioni 512x512 con valori di default pari a -1024 (tipico per il background di immagini CT)
    inner_array = image_crop # Copia l'immagine tagliata in un array separato per poi essere inserita nell'array principale

    # Calcoliamo gli indici di slicing per inserire l'array interno al centro dell'array esterno
    start_index = tuple((np.array(outer_shape) - np.array(inner_shape)) // 2) # Calcola gli indici di inizio per inserire l'immagine ritagliata (inner_array) al centro dell'array di 512x512
    end_index = tuple(start_index + np.array(inner_shape))  # Calcola gli indici di fine basati sulla dimensione dell'immagine ritagliata
    
    # Inseriamo l'array interno al centro dell'array esterno
    outer_array[start_index[0]:end_index[0], start_index[1]:end_index[1]] = inner_array # Inserisce l'immagine ritagliata al centro dell'array di 512x512

    return outer_array # Restituisce l'immagine finale (512x512) con l'immagine ritagliata centrata e il background a -1024

# Questa funzione crea e restituisce un DataLoader per il set di dati di addestramento, selezionando le immagini sorgenti o di riferimento per il training.
def get_train_loader(root, lung_coords,ref_dims, min_bound, max_bound, domains,
                     which='source', img_size=256, batch_size=8, prob=0.5, num_workers=4, resize=False): # root: percorso delle cartella dove sono memorizzati i file DICOM
                                                                                                         # batch_size= 8: numero di immagini per ogni batch
    print('Preparing DataLoader to fetch %s images '
          'during the training phase...' % which)

    T = None
    if resize == True:
        T = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC) # Se il parametro resize è True, definisce una trasformazione che ridimensiona le
                                                                                              # immagini a 256x256 usando un'interpolazione di tipo BICUBIC.

    if which == 'source':
        dataset = SourceDataset(root,lung_coords,ref_dims, min_bound, max_bound, domains, transform=T) # dataset con immagini sorgente
    elif which == 'reference':
        dataset = ReferenceDataset(root,lung_coords,ref_dims, min_bound, max_bound, domains, transform=T) # dataset con immagini di riferimento
    else:
        raise NotImplementedError

    sampler = _make_balanced_sampler(dataset.targets) # Viene creato un sampler bilanciato per le classi presenti nel dataset, utilizzando le etichette dei dati.
                                                      # Questo garantisce che i batch contengano un bilanciamento di classi.
    return data.DataLoader(dataset=dataset,
                           batch_size=batch_size,
                           sampler=sampler,
                           num_workers=num_workers,
                           pin_memory=True,
                           drop_last=True)  # Il DataLoader restituisce il dataset:
                                            # batch_size: numero di immagini per batch.
                                            # sampler: campionatore bilanciato.
                                            # num_workers: numero di thread per il caricamento dei dati.
                                            # pin_memory: abilita la memoria bloccata per un trasferimento più veloce su GPU.
                                            # drop_last=True: scarta l'ultimo batch se non è completo.


# Questa funzione crea un DataLoader per la fase di valutazione
# Rispetto al training, non utilizza un sampler bilanciato, ma carica i dati in modo sequenziale o mescolato.
def get_eval_loader(root, lung_coords, ref_dims, min_bound, max_bound,
                    img_size=256, batch_size=32,shuffle=True, num_workers=4, drop_last=False, resize=False):
    print('Preparing DataLoader for the evaluation phase...')

    T = None
    if resize == True:
        T = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC)

    dataset = DefaultDataset(root,lung_coords,ref_dims, min_bound, max_bound, img_size, transform=T) # Viene creato un dataset con le immagini di default.
                                                                                                     # Qui non si distinguono immagini sorgenti o di riferimento come nella fase di training.
                                                                                                     # inoltre la classe DefaultDataset estrae solo immagine e ID paziente, non estrae il dominio
                                                                                                     # di appartenenza dell'immagine
    return data.DataLoader(dataset=dataset,
                           batch_size=batch_size,
                           shuffle=shuffle,
                           num_workers=num_workers,
                           pin_memory=True,
                           drop_last=drop_last)

# Questa funzione crea un DataLoader per la fase di test (generazione), caricando immagini sorgenti. Funziona in modo
# simile a get_train_loader, ma senza utilizzare un sampler bilanciato.
def get_test_loader(root, lung_coords, ref_dims, min_bound, max_bound, domains, img_size=256, batch_size=32,
                    shuffle=True, num_workers=4, resize=False):
    print('Preparing DataLoader for the generation phase...')

    T = None
    if resize == True:
        T = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC)

    dataset = SourceDataset(root,lung_coords,ref_dims, min_bound, max_bound, domains, transform=T)
    return data.DataLoader(dataset=dataset,
                           batch_size=batch_size,
                           shuffle=shuffle,
                           num_workers=num_workers,
                           pin_memory=True)

# Questa classe gestisce il caricamento di batch di immagini e riferimenti, con la possibilità di generare input casuali
# per il training di reti GAN come StarGAN v2.
# In sintesi serve per caricare i dati in batch
# NB: non viene fornito il batc_size alla funzione direttamente perchè è gia gestito dal DataLoader fornito come argomento
class InputFetcher:
    def __init__(self, loader, loader_ref=None, latent_dim=16, mode=''):
        self.loader = loader # dataloader per le immagini sorgente
        self.loader_ref = loader_ref # dataloader opzionale per le immagini di riferimento
        self.latent_dim = latent_dim # dimensione del vettore latente
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # Se è disponibile una GPU, usa CUDA, altrimenti usa la CPU.
        self.mode = mode

    def _fetch_inputs(self):
        # Estrae un batch di immagini (x) e le etichette (y). Se l'iteratore è terminato (StopIteration), lo reinizializza.
        try:
            x, y = next(self.iter)  # Prova a estrarre un batch di immagini `x` e le corrispondenti etichette `y` dall'iteratore self.iter.
        except (AttributeError, StopIteration):  # Se l'iteratore non esiste (AttributeError) o è terminato (StopIteration):
            self.iter = iter(self.loader) # Reiniziualizza l'iteratore con il DataLoader. Quando l'iteratore del DataLoader raggiunge la fine
                                          # dei dati (o non è ancora stato inizializzato), lo reinizializza e riprende da capo, mantenendo il
                                          # flusso continuo dei dati.
            x, y = next(self.iter) # Estrae un nuovo batch dal loader rinnovato.
        return x, y  # Restituisce il batch di immagini e le etichette.

    def _fetch_refs(self): # funzione simili alla precedente ma lavora con loader_ref
        try:
            x, x2, y = next(self.iter_ref) # Prova a estrarre un batch di immagini di riferimento `x` e `x2` con le etichette `y`.
        except (AttributeError, StopIteration):
            self.iter_ref = iter(self.loader_ref)
            x, x2, y = next(self.iter_ref)
        return x, x2, y # Restituisce due batch di immagini di riferimento e le etichette.

    def __next__(self):
        x, y = self._fetch_inputs() # Estrae un batch di immagini sorgente `x` e le corrispondenti etichette `y`.
        #print(f"la shape di x è {x.shape}, dove la size in 0 è {x.size(0)}")
        if self.mode == 'train': # se siamo in modalità di training:
                                 # - oltre alle immagini sorgente appena estratte vengono estratte anche quelle di riferimento
                                 # - viene generato un vettore latente casuale (z_trg e z_trg2) per ciascun campione
            x_ref, x_ref2, y_ref = self._fetch_refs() # estrae immagini di riferimento e le etichette dal loader di riferimento
            z_trg = torch.randn(x.size(0), self.latent_dim) # Crea un vettore latente casuale `z_trg` della stessa dimensione del batch, per la trasformazione del dominio.
            z_trg2 = torch.randn(x.size(0), self.latent_dim) # Crea un secondo vettore latente `z_trg2`, usato in StarGANv2 per generare variazioni.
            inputs = Munch(x_src=x, y_src=y, y_ref=y_ref,
                           x_ref=x_ref, x_ref2=x_ref2,
                           z_trg=z_trg, z_trg2=z_trg2) #  Organizza tutti gli input in un oggetto di tipo `Munch` (simile a un dizionario con accesso tramite attributi).
        elif self.mode == 'val': # se siamo in modalità di validazione:
                                 # - oltre al batch di immagini sorgenti estratto prima dell'if viene estratto un batch di riferimento senza  la necessità di vettori latenti
            x_ref, y_ref = self._fetch_inputs() # Estrae un batch di immagini di riferimento e le etichette (senza secondo batch di immagini di riferimento).
            inputs = Munch(x_src=x, y_src=y,
                           x_ref=x_ref, y_ref=y_ref)
        elif self.mode == 'test':  # Se siamo in modalità di test:
                                   # - vengono caricate solo le immagini sorgente e le etichette (dominio) sorgente, senza immagini di riferimento o vettori latenti
            inputs = Munch(x=x, y=y) # Organizza semplicemente le immagini sorgenti `x` e le etichette `y`.
        else:
            raise NotImplementedError

        return Munch({k: v.to(self.device) # Converte tutti gli input su GPU (o CPU, a seconda di `self.device`).
                      for k, v in inputs.items()})  # Restituisce gli input convertiti su GPU in un oggetto `Munch`.