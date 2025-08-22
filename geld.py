import cv2
import pytesseract
import os
import fitz  # PyMuPDF
import numpy as np
import re
import pandas as pd

# --- WICHTIGE KONFIGURATION ---
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# --- PRÜFSUMMEN-TABELLE ---
CHECKSUM_MAP = {
    "EA": 1, "EB": 0, "EC": 8, "ED": 7, "FA": 0, "FM": 6, "EM": 7, "EN": 6,
    "MA": 2, "MB": 1, "MC": 0, "MD": 8, "MX": 1, "NA": 1, "NB": 0, "NC": 8,
    "ND": 7, "NN": 6, "NZ": 3, "PA": 8, "PB": 7, "PC": 6, "RA": 6, "RB": 5,
    "RC": 4, "RD": 3, "RE": 2, "RP": 0, "RR": 7, "SA": 5, "SB": 4, "SC": 3,
    "SD": 2, "SE": 1, "SF": 0, "SG": 8, "SH": 7, "SL": 3, "SM": 2, "SP": 8,
    "SR": 6, "ST": 4, "SU": 3, "SW": 1, "SX": 0, "TA": 4, "TC": 2, "TD": 1,
    "UA": 3, "UB": 2, "UC": 1, "UD": 0, "UE": 8, "UF": 7, "UG": 6, "UH": 5,
    "UM": 0, "UN": 8, "UP": 6, "UR": 4, "US": 3, "UT": 2, "VA": 2, "VB": 1,
    "VC": 0, "VD": 8, "VH": 4, "WA": 1, "WB": 0, "WM": 7, "XA": 0, "XZ": 2,
    "YA": 8, "YB": 7, "YY": 7, "ZA": 7, "ZB": 6, "ZC": 5, "ZD": 4
}

def bereinige_und_validiere_nummer(rohtext):
    if len(rohtext) >= 2:
        prefix_korrekturen = {'5': 'S', '2': 'Z', '8': 'B', '6': 'G', '0': 'D', '1': 'T'}
        praefix_chars = list(rohtext[:2])
        for i in range(len(praefix_chars)):
            char = praefix_chars[i]
            if char in prefix_korrekturen:
                praefix_chars[i] = prefix_korrekturen[char]
        rohtext = "".join(praefix_chars) + rohtext[2:]
    
    ersetzungen = {'$':'S', '€':'E', '¥':'V', 'B':'8', 'O':'0', 'I':'1', 'Z':'2', 'G':'6'}
    bereinigter_text = rohtext.upper()
    for falsch, richtig in ersetzungen.items():
        bereinigter_text = bereinigter_text.replace(falsch, richtig)
    bereinigter_text = re.sub(r'[^A-Z0-9]', '', bereinigter_text)

    if not re.match(r'^[A-Z]{2}\d{10}$', bereinigter_text): return None
    prefix = bereinigter_text[:2]
    if prefix not in CHECKSUM_MAP: return None
    nummern_teil = bereinigter_text[2:]
    erwarteter_rest = CHECKSUM_MAP[prefix]
    quersumme = sum(int(ziffer) for ziffer in nummern_teil)
    tatsaechlicher_rest = quersumme % 9
    return bereinigter_text if tatsaechlicher_rest == erwarteter_rest else None

def verarbeite_bild_fuer_ocr(bild):
    gueltige_nummern = []
    grau = cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY)
    _, schwarz_weiss_bild = cv2.threshold(grau, 128, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    erweitert = cv2.dilate(schwarz_weiss_bild, kernel, iterations=2)
    konturen, _ = cv2.findContours(erweitert, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for kontur in konturen:
        x, y, w, h = cv2.boundingRect(kontur)
        if w > 110 and w < 440 and h > 11 and h < 55:
            padding = 5
            roi = grau[max(0, y-padding):y+h+padding, max(0, x-padding):x+w+padding]
            config = "--psm 7"
            erkannter_text = pytesseract.image_to_string(roi, config=config)
            if erkannter_text.strip():
                validierte_nummer = bereinige_und_validiere_nummer(erkannter_text)
                if validierte_nummer and validierte_nummer not in gueltige_nummern:
                    gueltige_nummern.append(validierte_nummer)
    return gueltige_nummern

def extrahiere_seriennummern_aus_pdf(pdf_pfad):
    alle_nummern = []
    try:
        doc = fitz.open(pdf_pfad)
        for seite in doc:
            pix = seite.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            bild = cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
            alle_nummern.extend(verarbeite_bild_fuer_ocr(bild))
        doc.close()
    except Exception as e:
        print(f"Fehler bei der Verarbeitung von PDF {pdf_pfad}: {e}")
    return alle_nummern

def extrahiere_seriennummern_aus_bild(bild_pfad):
    try:
        bild = cv2.imread(bild_pfad)
        return verarbeite_bild_fuer_ocr(bild)
    except Exception as e:
        print(f"Fehler bei der Verarbeitung von Bild {bild_pfad}: {e}")
        return []

def stapelverarbeitung_ausfuehren(scan_ordner, log_ordner):
    """Führt den gesamten Prozess der Stapelverarbeitung aus."""
    
    # --- TEIL 1: ALLE SCANS VERARBEITEN ---
    print(f"--- Beginne OCR-Prozess im Ordner: '{scan_ordner}' ---")
    alle_ocr_nummern = set()
    for dateiname in os.listdir(scan_ordner):
        voller_pfad = os.path.join(scan_ordner, dateiname)
        print(f"Lese Datei: {dateiname}")
        nummern_der_datei = []
        if dateiname.lower().endswith('.pdf'):
            nummern_der_datei = extrahiere_seriennummern_aus_pdf(voller_pfad)
        elif dateiname.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff')):
            nummern_der_datei = extrahiere_seriennummern_aus_bild(voller_pfad)
        
        if nummern_der_datei:
            print(f"  -> {len(nummern_der_datei)} gültige Nummern gefunden.")
            alle_ocr_nummern.update(nummern_der_datei)

    if not alle_ocr_nummern:
        print("\nKeine Seriennummern in den Scan-Dateien gefunden. Prozess wird beendet.")
        return

    print(f"\n✔️ OCR-Prozess abgeschlossen. Insgesamt {len(alle_ocr_nummern)} eindeutige Seriennummern gefunden.")

     # --- TEIL 2: GEGEN ALLE LOG-DATEIEN PRÜFEN (wird angepasst) ---
    print(f"\n--- Beginne Abgleich mit Log-Dateien im Ordner: '{log_ordner}' ---")
    ergebnis_map = {}
    for log_dateiname in os.listdir(log_ordner):
        voller_log_pfad = os.path.join(log_ordner, log_dateiname)
        print(f"Prüfe Log-Datei: {log_dateiname}")
        
        try:
            zeilen_der_datei = []
            # --- START DER ÄNDERUNG: DATEITYP PRÜFEN ---
            if log_dateiname.lower().endswith('.txt'):
                # Methode für Textdateien
                with open(voller_log_pfad, 'r', encoding='utf-8') as f:
                    zeilen_der_datei = f.readlines()
            
            elif log_dateiname.lower().endswith('.xlsx'):
                # Neue Methode für Excel-Dateien
                df = pd.read_excel(voller_log_pfad, header=None)
                # Nimm alle Werte aus der ersten Spalte und wandle sie in eine Liste um
                zeilen_der_datei = df[0].astype(str).tolist()
            
            else:
                # Überspringe unbekannte Dateitypen
                print(f"  -> Überspringe Datei, da Endung nicht .txt oder .xlsx ist.")
                continue
            # --- ENDE DER ÄNDERUNG ---

            # Die weitere Verarbeitung der Zeilen bleibt für beide Dateitypen gleich
            for zeile in zeilen_der_datei:
                if not zeile.strip(): continue
                seriennummer_log = zeile.strip().split(';')[-1].strip()
                
                if seriennummer_log in alle_ocr_nummern:
                    ergebnis_map.setdefault(seriennummer_log, []).append(log_dateiname)

        except Exception as e:
            print(f"  -> Fehler beim Lesen der Log-Datei: {e}")

    # --- TEIL 3: ERGEBNISSE AUSGEBEN ---
    if not ergebnis_map:
        print("\nℹ️ Keine Übereinstimmungen zwischen den Scans und den Log-Dateien gefunden.")
        return
        
    print("\n" + "="*50)
    print("✅ ERGEBNISSE DES ABGLEICHS ✅")
    print("="*50)
    print("Die folgenden, in den Scans erkannten Seriennummern wurden auch in den Log-Dateien gefunden:\n")
    
    for nummer, fundorte in sorted(ergebnis_map.items()):
        print(f"- Seriennummer: {nummer}")
        print(f"  Gefunden in: {', '.join(fundorte)}\n")

# --- ANWENDUNGSBEISPIEL ---
if __name__ == "__main__":
    # Definiere hier die Ordner, die verwendet werden sollen.
    SCAN_ORDNER = "scans"
    LOG_ORDNER = "logs"

    # Stelle sicher, dass die Ordner existieren
    if not os.path.isdir(SCAN_ORDNER):
        print(f"Fehler: Der Scan-Ordner '{SCAN_ORDNER}' existiert nicht. Bitte erstelle ihn.")
    elif not os.path.isdir(LOG_ORDNER):
        print(f"Fehler: Der Log-Ordner '{LOG_ORDNER}' existiert nicht. Bitte erstelle ihn.")
    else:
        stapelverarbeitung_ausfuehren(SCAN_ORDNER, LOG_ORDNER)