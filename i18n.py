"""English and Hindi interface text.

Templates call `_('English text')`; with Hindi selected (the language link,
or ?lang=hi) the Hindi translation below is shown instead. To add a language,
add a dictionary to LANGUAGES with the same English keys.
"""
HINDI = {
    'Number Plate Detection': 'नंबर प्लेट पहचान',
    'Upload a photo of a vehicle. The app finds each number plate and reads it.':
        'वाहन की फ़ोटो अपलोड करें। ऐप हर नंबर प्लेट ढूँढकर उसे पढ़ता है।',
    'Photos are processed in memory and not stored.': 'फ़ोटो केवल मेमोरी में प्रोसेस होती हैं, सहेजी नहीं जातीं।',
    'Detect': 'पहचानें',
    'Found': 'मिलीं',
    'plate(s)': 'प्लेट',
    'No number plate found in this photo.': 'इस फ़ोटो में कोई नंबर प्लेट नहीं मिली।',
    'Close-up of detected plate': 'पहचानी गई प्लेट का क्लोज़-अप',
    'Photo with detected plates outlined': 'पहचानी गई प्लेटों के साथ फ़ोटो',
    'Detection': 'पहचान',
    'Reading': 'पढ़ना',
    'Could not read the characters': 'अक्षर पढ़े नहीं जा सके',
    'Uncertain reading: check the close-up': 'अनिश्चित पढ़ाई: क्लोज़-अप जाँचें',
    'Could also be': 'यह भी हो सकता है',
    'Vehicle': 'वाहन',
    'car': 'कार', 'motorcycle': 'मोटरसाइकिल', 'bus': 'बस', 'truck': 'ट्रक', 'bicycle': 'साइकिल',
    'Tip: small or blurry plates read poorly. Use the original camera photo, get closer, or use optical zoom.':
        'सुझाव: छोटी या धुंधली प्लेटें ठीक से नहीं पढ़ी जातीं। कैमरे की मूल फ़ोटो लें, पास जाएँ या ऑप्टिकल ज़ूम का उपयोग करें।',
    'Traffic desk': 'ट्रैफ़िक डेस्क',
    'Public check': 'सार्वजनिक जाँच',
    'Log in': 'लॉग इन',
    'Log out': 'लॉग आउट',
    'Username': 'उपयोगकर्ता नाम',
    'Password': 'पासवर्ड',
    'Wrong username or password.': 'उपयोगकर्ता नाम या पासवर्ड गलत है।',
    'Please log in to use the traffic desk.': 'ट्रैफ़िक डेस्क के लिए कृपया लॉग इन करें।',
    'You do not have permission for that.': 'आपको इसकी अनुमति नहीं है।',
    'Log readings': 'पढ़ाई दर्ज करें',
    'Search': 'खोजें',
    'Dashboard': 'डैशबोर्ड',
    'Review': 'समीक्षा',
    'Watch-list': 'निगरानी सूची',
    'Alerts': 'अलर्ट',
    'Users': 'उपयोगकर्ता',
    'Audit log': 'ऑडिट लॉग',
    'Camera or location': 'कैमरा या स्थान',
    'Photo or video': 'फ़ोटो या वीडियो',
    'Log': 'दर्ज करें',
    'Logged': 'दर्ज किया',
    'Watch-list match': 'निगरानी सूची मिलान',
    'Plate': 'प्लेट',
    'Time (UTC)': 'समय (UTC)',
    'Source': 'स्रोत',
    'Region': 'क्षेत्र',
    'State': 'राज्य',
    'Confidence': 'विश्वास',
    'Status': 'स्थिति',
    'From': 'से',
    'To': 'तक',
    'Any': 'कोई भी',
    'Needs review': 'समीक्षा बाकी',
    'Export CSV': 'CSV डाउनलोड',
    'No readings found.': 'कोई रिकॉर्ड नहीं मिला।',
    'auto': 'स्वचालित', 'confirmed': 'पुष्ट', 'corrected': 'सुधारा गया', 'rejected': 'अस्वीकृत',
    'Confirm': 'पुष्टि करें',
    'Correct to': 'सुधारें',
    'Reject': 'अस्वीकार करें',
    'Nothing to review.': 'समीक्षा के लिए कुछ नहीं।',
    'Uncertain readings wait here until a person confirms, corrects or rejects them. Never act on an unchecked reading.':
        'अनिश्चित पढ़ाइयाँ यहाँ तब तक रहती हैं जब तक कोई व्यक्ति उनकी पुष्टि, सुधार या अस्वीकार न करे। बिना जाँची पढ़ाई पर कार्रवाई न करें।',
    'Reason': 'कारण',
    'Add': 'जोड़ें',
    'Remove': 'हटाएँ',
    'Added by': 'जोड़ने वाले',
    'Watch-list is empty.': 'निगरानी सूची खाली है।',
    'Open alerts': 'खुले अलर्ट',
    'No open alerts.': 'कोई खुला अलर्ट नहीं।',
    'Seen': 'देखा गया',
    'Read as': 'पढ़ा गया',
    'Verified': 'सत्यापित',
    'False match': 'गलत मिलान',
    'Last 24 hours': 'पिछले 24 घंटे',
    'Last 7 days': 'पिछले 7 दिन',
    'Readings': 'पढ़ाइयाँ',
    'Uncertain': 'अनिश्चित',
    'Waiting for review': 'समीक्षा की प्रतीक्षा',
    'Readings per hour': 'प्रति घंटा पढ़ाइयाँ',
    'By state (Indian plates)': 'राज्य के अनुसार (भारतीय प्लेटें)',
    'By vehicle type': 'वाहन प्रकार के अनुसार',
    'By camera or source': 'कैमरा या स्रोत के अनुसार',
    'No data yet.': 'अभी कोई डेटा नहीं।',
    'Role': 'भूमिका',
    'Active': 'सक्रिय',
    'Disable': 'निष्क्रिय करें',
    'Enable': 'सक्रिय करें',
    'New API key': 'नई API कुंजी',
    'Add user': 'उपयोगकर्ता जोड़ें',
    'API key (shown once, copy it now)': 'API कुंजी (केवल एक बार दिखेगी, अभी कॉपी करें)',
    'Action': 'कार्य',
    'Detail': 'विवरण',
    'User': 'उपयोगकर्ता',
    'frames': 'फ़्रेम',
    'Too many requests. Please wait a minute and try again.': 'बहुत अधिक अनुरोध। कृपया एक मिनट रुककर फिर कोशिश करें।',
    'Readings are deleted after': 'पढ़ाइयाँ इतने दिनों बाद हटा दी जाती हैं:',
    'days': 'दिन',

    # The in-browser demo (web/). Keys are the English text of the page, with
    # {placeholders} filled in by web/app.js.
    'Number Plate Reader': 'नंबर प्लेट रीडर',
    'Number Plate Reader: try it in your browser': 'नंबर प्लेट रीडर: अपने ब्राउज़र में आज़माएँ',
    'Source code and results': 'सोर्स कोड और परिणाम',
    'Read a number plate from a photo': 'फ़ोटो से नंबर प्लेट पढ़ें',
    'Upload a photo of a vehicle. The page finds each number plate and reads it, including Indian plates.':
        'वाहन की फ़ोटो चुनें। यह पेज हर नंबर प्लेट ढूँढकर उसे पढ़ता है, भारतीय प्लेटें भी।',
    'Everything runs in your browser: the photo is not uploaded anywhere.':
        'सब कुछ आपके ब्राउज़र में ही चलता है: फ़ोटो कहीं अपलोड नहीं होती।',
    'Choose a photo': 'फ़ोटो चुनें',
    'Try the sample photo': 'नमूना फ़ोटो आज़माएँ',
    'Loading the models (about {mb} MB, once; later visits use the saved copy)…':
        'मॉडल लोड हो रहे हैं (लगभग {mb} MB, केवल पहली बार; बाद में सहेजी हुई कॉपी इस्तेमाल होगी)…',
    'Ready. Choose a photo, or try the sample.': 'तैयार। फ़ोटो चुनें या नमूना फ़ोटो आज़माएँ।',
    'Reading the photo…': 'फ़ोटो पढ़ी जा रही है…',
    'Looking for plates… part {n} of {total}': 'प्लेटें ढूँढी जा रही हैं… {total} में से भाग {n}',
    'Found 1 plate in {s} s.': '{s} सेकंड में 1 प्लेट मिली।',
    'Found {n} plates in {s} s.': '{s} सेकंड में {n} प्लेटें मिलीं।',
    'Could not read that image: {error}': 'यह इमेज पढ़ी नहीं जा सकी: {error}',
    'The models could not be loaded: {error}. Try reloading the page.':
        'मॉडल लोड नहीं हो सके: {error}। पेज दोबारा लोड करके देखें।',
    'Green readings are confident; orange ones are uncertain and should be checked against the close-up.':
        'हरी पढ़ाइयाँ भरोसेमंद हैं; नारंगी पढ़ाइयाँ अनिश्चित हैं, उन्हें क्लोज़-अप से मिलाकर जाँचें।',
    'How it works': 'यह कैसे काम करता है',
    'A YOLO26s detector finds the plates. A plate reader fine-tuned on Indian and blurry plates reads each one first, '
    'and its reading is used if it fits an Indian format (<code>MH 12 AB 1234</code>, <code>22 BH 1234 AA</code>) with a '
    'real state and district. Other plates go to a global reader trained on plates from 65+ countries, and two more '
    'readers double-check it; if they disagree, the reading is marked uncertain.':
        'YOLO26s डिटेक्टर प्लेटें ढूँढता है। भारतीय और धुंधली प्लेटों पर प्रशिक्षित एक रीडर हर प्लेट को पहले पढ़ता है। '
        'अगर उसकी पढ़ाई किसी भारतीय प्रारूप (<code>MH 12 AB 1234</code>, <code>22 BH 1234 AA</code>) में असली राज्य और '
        'ज़िले के साथ सही बैठती है, तो वही इस्तेमाल होती है। बाकी प्लेटें 65 से ज़्यादा देशों की प्लेटों पर प्रशिक्षित '
        'एक वैश्विक रीडर पढ़ता है, और दो और रीडर उसकी जाँच करते हैं; अगर वे सहमत नहीं होते, तो पढ़ाई अनिश्चित मानी जाती है।',
    "This page runs the same models as the project's web app, using ONNX Runtime Web. Readings match the app's on 393 "
    'of 400 test plates; the rest were uncertain readings in both. To keep big photos quick, plates are looked for in a '
    'copy of the photo at most 1920 px wide and read from the full-size photo. The full app adds a JSON API, video, '
    'vehicle types and a logged-in traffic desk.':
        'यह पेज ONNX Runtime Web की मदद से वही मॉडल चलाता है जो प्रोजेक्ट का वेब ऐप चलाता है। 400 में से 393 परीक्षण '
        'प्लेटों पर इसकी पढ़ाई ऐप जैसी ही है; बाकी दोनों में अनिश्चित थीं। बड़ी फ़ोटो जल्दी प्रोसेस हों, इसलिए प्लेटें '
        'फ़ोटो की अधिकतम 1920 px चौड़ी कॉपी में ढूँढी जाती हैं और पूरे आकार की फ़ोटो से पढ़ी जाती हैं। पूरे ऐप में '
        'JSON API, वीडियो, वाहन का प्रकार और लॉग-इन वाला ट्रैफ़िक डेस्क भी है।',
    'A reading is a lead to check, not proof: do not use it alone to fine or stop anyone.':
        'पढ़ाई केवल जाँच का संकेत है, सबूत नहीं: सिर्फ़ इसके आधार पर किसी पर जुर्माना न लगाएँ और न किसी को रोकें।',
    'DATA 606 Capstone project. Models: YOLO26 (AGPL-3.0) and fast-plate-ocr (MIT).':
        'DATA 606 कैपस्टोन प्रोजेक्ट। मॉडल: YOLO26 (AGPL-3.0) और fast-plate-ocr (MIT)।',
}

LANGUAGES = {'en': {}, 'hi': HINDI}


def translate(text, lang):
    return LANGUAGES.get(lang, {}).get(text, text)
