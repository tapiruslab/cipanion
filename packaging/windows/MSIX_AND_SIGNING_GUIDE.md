# Eliminating Windows SmartScreen for Free (Malaysia-Compatible Guide)

Because **Cipanion** is open-source (`Apache-2.0`), you do **not** need to pay hundreds of dollars per year for a commercial code-signing certificate or use Azure Artifact Signing (whose Public Trust validation does not currently cover Malaysia).

Use either or both of the free routes below:

---

## Route 1: Microsoft Store (`MSIX`) — Best for Everyday Windows Users ($0)

Microsoft permanently waived individual developer registration fees ($0) and supports Malaysia via [storedeveloper.microsoft.com](https://storedeveloper.microsoft.com) (verification uses government ID + selfie). Apps published through Microsoft Store are automatically signed by Microsoft, eliminating SmartScreen warnings completely.

### Step-by-Step Setup

1. Register a **Microsoft Store** developer account via `https://storedeveloper.microsoft.com` and open **Microsoft Partner Center**:
   - **Individual Account ($0 free, Malaysia ID + selfie):** Microsoft binds `<PublisherDisplayName>` to your legal ID name (`Ahmad Faiz`). You can still feature **Tapirus Tech Lab** in the Store listing title/description, support links, and app copyright.
   - **Company Account (SSM-registered business):** Required if you want the Windows Store badge `<PublisherDisplayName>` itself to read **`Tapirus Tech Lab`** (must match your registered business name in Partner Center -> Product Identity).
2. Reserve your app name (for example `Cipanion Studio`).
3. Copy your exact assigned identity strings from **Partner Center -> Product Management -> Product Identity** (MSIX upload validation requires `Identity Name`, `Publisher`, and `PublisherDisplayName` to match Partner Center verbatim):
   - **Package/Identity/Name** (e.g. `TapirusTechLab.CipanionStudio`)
   - **Package/Identity/Publisher** (e.g. `CN=XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX`)
   - **Package/Properties/PublisherDisplayName** (e.g. `Tapirus Tech Lab` for Company account, or `Ahmad Faiz` for Individual account)
4. Build a Store-ready `.msix` locally:
   ```powershell
   powershell -ExecutionPolicy Bypass -File packaging\windows\msix\build-msix.ps1 `
     -Mode Store `
     -IdentityName "YOUR_IDENTITY_NAME" `
     -Publisher "CN=YOUR_PARTNER_CENTER_GUID" `
     -PublisherDisplayName "EXACT_PARTNER_CENTER_PUBLISHER_DISPLAY_NAME"
   ```
   Upload the generated `dist\Cipanion-Studio-<version>-Windows-x64-store.msix` directly to Partner Center (do **not** self-sign a Store submission; Partner Center signs it automatically after certification).
5. To automate this in GitHub Releases, add three Repository Secrets:
   - `MS_STORE_IDENTITY_NAME`
   - `MS_STORE_PUBLISHER_ID`
   - `MS_STORE_PUBLISHER_DISPLAY`

### Local Unsigned Testing on Windows 10/11

Before submitting to the Store, you can test installing Cipanion as an MSIX app locally:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\msix\build-msix.ps1 -Mode LocalDev
Add-AppxPackage -Path .\dist\Cipanion-Studio-0.3.11-Windows-x64.msix -AllowUnsigned
```

Note: Enable **Developer Mode** under Windows Settings -> Privacy & security -> For developers for `-AllowUnsigned` sideloading.

---

## Route 2: SignPath Foundation — Free Open-Source Signing for GitHub Releases ($0)

For direct web/GitHub downloads (`cipanion.exe`, `cipanion-studio.exe`, and `Cipanion-Studio-*-setup.exe`):

1. Apply for the free **Open Source** plan at `https://about.signpath.io/product/open-source` (`Apache-2.0`, public repository `https://github.com/tapiruslab/cipanion`).
2. Follow SignPath's GitHub Actions integration to sign built release artifacts under the **SignPath Foundation** OV certificate (no USB hardware token required, works worldwide including Malaysia).
