"""The one shared translation dictionary for the app's interface (English / Deutsch).

TEXT maps a message key to its text in each language; t() looks one up and
fills its {placeholders}. Only display text lives here: widget values,
stored ticket data and the priority policy stay the same in every language.

The priority questions keep their English answer labels as the stable values
(ticket_priority_form.QUESTIONS), so their English text is taken from there and
only the German text is written here; translate_answer() turns a stable
answer label into the label to show.
"""

from tickets import ticket_priority_form as form

LANGUAGES = {"en": "English", "de": "Deutsch"}
DEFAULT_LANGUAGE = "en"

TEXT = {
    # Language selector (the same bilingual label in both languages)
    "language": {"en": "Language / Sprache", "de": "Language / Sprache"},

    # New ticket form
    "new_ticket": {"en": "New ticket", "de": "Neues Ticket"},
    "diagnostics_it": {"en": "Diagnostics (IT only)", "de": "Diagnose (nur IT)"},
    "abstain_hint": {
        "en": "The guides don't cover this. You can open a ticket draft for IT; nothing is sent until you save it.",
        "de": "Die Anleitungen decken das nicht ab. Sie können einen Ticketentwurf für die IT öffnen; "
              "gesendet wird erst, wenn Sie ihn speichern."},
    "title": {"en": "Title", "de": "Titel"},
    "description": {"en": "Description", "de": "Beschreibung"},
    "department": {"en": "Department", "de": "Abteilung"},
    "department_help": {
        "en": "Your department. Choose Unknown if you are not sure; it does not change the priority.",
        "de": "Ihre Abteilung. Wählen Sie „Unbekannt“, wenn Sie unsicher sind; die Priorität ändert sich dadurch nicht."},
    "department_sales": {"en": "Sales", "de": "Vertrieb"},
    "department_marketing": {"en": "Marketing", "de": "Marketing"},
    "department_hr": {"en": "HR", "de": "Personalabteilung (HR)"},
    "department_unknown": {"en": "Unknown", "de": "Unbekannt"},
    "saved_department": {"en": "Department: {department}", "de": "Abteilung: {department}"},
    "priority_header": {"en": "Priority questions", "de": "Fragen zur Priorität"},
    "priority_caption": {
        "en": "Answer what you know. Choose Unknown for anything you cannot confirm: IT then sets the "
              "priority, and there is no SLA deadline until it does.",
        "de": "Beantworten Sie, was Sie wissen. Wählen Sie „Unbekannt“, wenn Sie etwas nicht sicher bestätigen "
              "können: Dann legt die IT die Priorität fest, und bis dahin gibt es keine SLA-Frist."},
    "special_header": {"en": "Special situations", "de": "Besondere Situationen"},
    "images_label": {"en": "Images (optional)", "de": "Bilder (optional)"},
    "images_caption": {
        "en": "Up to {max} PNG or JPEG images, 5 MiB each. They are only stored with the ticket.",
        "de": "Bis zu {max} PNG- oder JPEG-Bilder, je 5 MiB. Sie werden nur mit dem Ticket gespeichert."},
    "image_alt": {"en": "Attached image {name}", "de": "Angehängtes Bild {name}"},
    "read_text": {"en": "Read screenshot text", "de": "Text aus Screenshot lesen"},
    "reading_text": {"en": "Reading text locally...", "de": "Text wird lokal gelesen …"},
    "text_read_caption": {"en": "Text read locally from this image:", "de": "Lokal aus diesem Bild gelesener Text:"},
    "ocr_error": {"en": "Could not read text from this image.", "de": "Der Text dieses Bildes konnte nicht gelesen werden."},
    "no_text_found": {"en": "No readable text found in this image.", "de": "In diesem Bild wurde kein lesbarer Text gefunden."},
    # Screenshot search in the chat
    "shot_search": {"en": "Search with screenshots", "de": "Mit Screenshots suchen"},
    "shot_caption": {
        "en": "Up to {max} PNG or JPEG screenshots, 5 MiB each. The text is read on this computer; check and edit "
              "it before you search. Only the text you approve is searched. The images are not sent and not saved.",
        "de": "Bis zu {max} PNG- oder JPEG-Screenshots, je 5 MiB. Der Text wird auf diesem Computer gelesen; prüfen "
              "und bearbeiten Sie ihn vor der Suche. Gesucht wird nur der Text, den Sie freigeben. Die Bilder werden "
              "weder gesendet noch gespeichert."},
    "shot_images_label": {"en": "Screenshots", "de": "Screenshots"},
    "shot_text_label": {"en": "Text to search (check and edit it first)",
                        "de": "Suchtext (bitte zuerst prüfen und bearbeiten)"},
    "shot_search_button": {"en": "Search", "de": "Suchen"},
    "shot_searching": {"en": "Searching...", "de": "Suche läuft …"},
    "shot_no_text": {
        "en": "No readable text was found in the screenshots. Type the error message yourself, or describe the problem.",
        "de": "In den Screenshots wurde kein lesbarer Text gefunden. Tippen Sie die Fehlermeldung selbst ein oder "
              "beschreiben Sie das Problem."},
    "shot_ocr_failed": {"en": "Could not read text from {count} screenshot(s).",
                        "de": "Aus {count} Screenshot(s) konnte kein Text gelesen werden."},
    "shot_empty": {"en": "Enter or read some text to search first.",
                   "de": "Geben Sie zuerst einen Suchtext ein oder lesen Sie ihn aus den Screenshots."},
    "shot_unreadable": {
        "en": "This text is not readable enough to search, so nothing was searched. Correct it or type the exact "
              "error message.",
        "de": "Dieser Text ist für eine Suche nicht lesbar genug, daher wurde nichts gesucht. Korrigieren Sie ihn "
              "oder tippen Sie die genaue Fehlermeldung ein."},
    "shot_guide_local": {
        "en": "Found by the exact error code in the approved guides, on this computer. No AI was used.",
        "de": "Über den genauen Fehlercode in den freigegebenen Anleitungen gefunden, auf diesem Computer. "
              "Es wurde keine KI verwendet."},
    "shot_no_support": {
        "en": "No approved guide or documentation source supports an answer for this text, so none is given. "
              "You can open a ticket draft for IT; nothing is sent until you save it.",
        "de": "Keine freigegebene Anleitung und keine Dokumentationsquelle stützt eine Antwort auf diesen Text, "
              "daher wird keine gegeben. Sie können einen Ticketentwurf für die IT öffnen; gesendet wird erst, "
              "wenn Sie ihn speichern."},
    "shot_searched": {"en": "Searched in the documentation with only this text (no images):",
                      "de": "In der Dokumentation nur mit diesem Text gesucht (ohne Bilder):"},
    "shot_sources": {"en": "Sources", "de": "Quellen"},
    "shot_error": {"en": "The search failed. Please try again.",
                   "de": "Die Suche ist fehlgeschlagen. Bitte versuchen Sie es erneut."},
    "shot_image_alt": {"en": "Screenshot {name} for the search", "de": "Screenshot {name} für die Suche"},
    "shot_new_search": {"en": "New screenshot search", "de": "Neue Screenshot-Suche"},
    "shot_history": {"en": "Earlier searches in this session", "de": "Frühere Suchen in dieser Sitzung"},
    "shot_history_item": {"en": "Search {number}", "de": "Suche {number}"},
    "voice_search": {"en": "Voice search", "de": "Sprachsuche"},
    "voice_caption": {
        "en": "Record up to {max} seconds. Speech is transcribed on this computer; the audio is not saved or sent. "
              "If your browser blocks the microphone, allow it in the site settings and record again.",
        "de": "Nehmen Sie bis zu {max} Sekunden auf. Die Sprache wird auf diesem Computer verschriftet; die Aufnahme "
              "wird weder gespeichert noch gesendet. Blockiert Ihr Browser das Mikrofon, erlauben Sie es in den "
              "Website-Einstellungen und nehmen Sie erneut auf.",
    },
    "voice_language": {"en": "Spoken language", "de": "Gesprochene Sprache"},
    "voice_record": {"en": "Record your question", "de": "Frage aufnehmen"},
    "voice_transcribing": {"en": "Transcribing on this computer...", "de": "Verschriftung auf diesem Computer …"},
    "voice_silence": {"en": "No speech was detected. Please record again.",
                      "de": "Es wurde keine Sprache erkannt. Bitte nehmen Sie erneut auf."},
    "voice_too_long": {"en": "The recording is longer than {max} seconds. Please record a shorter question.",
                       "de": "Die Aufnahme ist länger als {max} Sekunden. Bitte nehmen Sie eine kürzere Frage auf."},
    "voice_invalid": {"en": "The recording could not be read. Please record again.",
                      "de": "Die Aufnahme konnte nicht gelesen werden. Bitte nehmen Sie erneut auf."},
    "voice_no_model": {"en": "Voice search is not set up on this computer yet. Please contact IT.",
                       "de": "Die Sprachsuche ist auf diesem Computer noch nicht eingerichtet. Bitte wenden Sie "
                             "sich an die IT."},
    "voice_error": {"en": "The transcription failed. Please record again.",
                    "de": "Die Verschriftung ist fehlgeschlagen. Bitte nehmen Sie erneut auf."},
    "voice_transcript": {"en": "Transcript", "de": "Verschriftung"},
    "voice_accept": {"en": "Search with this text", "de": "Mit diesem Text suchen"},
    "voice_again": {"en": "Record again", "de": "Erneut aufnehmen"},
    "voice_new": {"en": "New voice", "de": "Neue Aufnahme"},
    "voice_new_help": {"en": "Opens an empty recorder. Earlier answers and their IT tickets stay below.",
                       "de": "Öffnet eine leere Aufnahme. Frühere Antworten und ihre IT-Tickets bleiben erhalten."},
    "voice_searching": {"en": "Searching...", "de": "Suche läuft …"},
    "voice_no_support": {
        "en": "No documentation source supports an answer to this question.",
        "de": "Keine Dokumentationsquelle stützt eine Antwort auf diese Frage.",
    },
    "voice_searched": {"en": "Searched in the documentation with only this text (no audio):",
                       "de": "In der Dokumentation nur mit diesem Text gesucht (ohne Audio):"},
    "voice_search_error": {"en": "The search failed. Please try again.",
                           "de": "Die Suche ist fehlgeschlagen. Bitte versuchen Sie es erneut."},
    "voice_ticket_button": {"en": "Send to IT review", "de": "An die IT-Prüfung senden"},
    "voice_ticket_preview": {"en": "Ticket preview", "de": "Ticket-Vorschau"},
    "voice_ticket_title": {"en": "Voice request: {words}", "de": "Sprachanfrage: {words}"},
    "voice_ticket_priority": {"en": "Priority", "de": "Priorität"},
    "voice_ticket_pending": {"en": "Pending IT review (no SLA deadline until IT sets it)",
                             "de": "Prüfung durch die IT ausstehend (keine SLA-Frist, bis die IT sie festlegt)"},
    "voice_ticket_note": {
        "en": "Nothing is saved until you confirm. Only this text is stored, never the audio.",
        "de": "Es wird nichts gespeichert, bis Sie bestätigen. Gespeichert wird nur dieser Text, nie die Aufnahme.",
    },
    "voice_ticket_confirm": {"en": "Confirm and send to IT", "de": "Bestätigen und an die IT senden"},
    "voice_ticket_cancel": {"en": "Cancel", "de": "Abbrechen"},
    "voice_ticket_saved": {
        "en": "Ticket **{ticket_id}** was sent to the IT review queue. Its priority is pending IT review.",
        "de": "Ticket **{ticket_id}** wurde an die IT-Prüfung gesendet. Die Priorität legt die IT fest.",
    },
    "voice_ticket_sent": {"en": "Sent to IT as {ticket_id}", "de": "An die IT gesendet als {ticket_id}"},
    "voice_ticket_error": {"en": "The ticket could not be saved. Please try again.",
                           "de": "Das Ticket konnte nicht gespeichert werden. Bitte versuchen Sie es erneut."},
    "guide_header": {"en": "Approved guide for {code}", "de": "Freigegebene Anleitung für {code}"},
    "guide_tried": {"en": "I tried it; still not fixed",
                    "de": "Ich habe es versucht; das Problem besteht weiterhin"},
    "guide_step": {"en": "Which step did you try?", "de": "Welchen Schritt haben Sie versucht?"},
    "guide_step_missing": {
        "en": "Please write which step of the guide you tried, or clear “I tried it; still not fixed”.",
        "de": "Bitte schreiben Sie, welchen Schritt der Anleitung Sie versucht haben, oder entfernen Sie "
              "„Ich habe es versucht; das Problem besteht weiterhin“."},
    "guide_feedback_saved": {
        "en": "Saved with the ticket: you tried {section} (version {version}) and it is still not fixed.",
        "de": "Mit dem Ticket gespeichert: Sie haben {section} (Version {version}) versucht, "
              "und das Problem besteht weiterhin."},
    "guide_source": {
        "en": "Source: {document} – {title} ({path}) · Section: {section} · Version: {version}",
        "de": "Quelle: {document} – {title} ({path}) · Abschnitt: {section} · Version: {version}"},
    "use_text": {"en": "Use screenshot text", "de": "Screenshot-Text übernehmen"},
    "use_text_help": {
        "en": "Fills only empty fields with the text read above and the exact error code.",
        "de": "Füllt nur leere Felder mit dem oben gelesenen Text und dem genauen Fehlercode."},
    "save": {"en": "Save ticket", "de": "Ticket speichern"},

    # Notice after "Use screenshot text"
    "draft_filled": {"en": "Filled from screenshot text: {fields}.", "de": "Aus dem Screenshot-Text ausgefüllt: {fields}."},
    "draft_kept": {"en": "Kept your text in: {fields}.", "de": "Ihr Text wurde beibehalten in: {fields}."},
    "draft_check": {
        "en": "Please check the draft and answer the priority questions yourself.",
        "de": "Bitte prüfen Sie den Entwurf und beantworten Sie die Fragen zur Priorität selbst."},
    "field_title": {"en": "title", "de": "Titel"},
    "field_description": {"en": "description", "de": "Beschreibung"},
    "and": {"en": " and ", "de": " und "},

    # Validation
    "fill_in": {"en": "Please fill in: {fields}.", "de": "Bitte ausfüllen: {fields}."},
    "answer_all": {
        "en": "Please answer every priority question (choose Unknown if you are not sure): {questions}",
        "de": "Bitte beantworten Sie alle Fragen zur Priorität (wählen Sie „Unbekannt“, wenn Sie unsicher sind): "
              "{questions}"},
    "images_rejected": {"en": "Images not accepted: {problems}.", "de": "Bilder nicht akzeptiert: {problems}."},
    "image_too_many": {"en": "at most {max} images are allowed ({count} given)",
                       "de": "höchstens {max} Bilder erlaubt ({count} ausgewählt)"},
    "image_too_large": {"en": "{name} is larger than 5 MiB", "de": "{name} ist größer als 5 MiB"},
    "image_not_image": {"en": "{name} is not a PNG or JPEG image", "de": "{name} ist kein PNG- oder JPEG-Bild"},
    "remove_images": {"en": "Remove the images that were not accepted before saving.",
                      "de": "Entfernen Sie vor dem Speichern die nicht akzeptierten Bilder."},
    "save_error": {"en": "Sorry, the ticket could not be saved. Please try again.",
                   "de": "Das Ticket konnte leider nicht gespeichert werden. Bitte versuchen Sie es erneut."},

    # Confirmation after saving
    "saved": {"en": "Ticket saved. Ticket ID: **{ticket_id}**", "de": "Ticket gespeichert. Ticket-ID: **{ticket_id}**"},
    "priority_set": {
        "en": "Priority: **{priority}** (rule {rule}), set by the priority policy from your answers.",
        "de": "Priorität: **{priority}** (Regel {rule}), von der Prioritätsrichtlinie anhand Ihrer Antworten "
              "festgelegt."},
    "pending_saved": {
        "en": "Priority: pending IT review. IT will set the priority; there is no SLA deadline until then.",
        "de": "Priorität: Prüfung durch die IT ausstehend. Die IT legt die Priorität fest; bis dahin gibt es "
              "keine SLA-Frist."},
    "reason_conflict": {"en": "Some of your answers contradict each other, so IT will check them.",
                        "de": "Einige Ihrer Antworten widersprechen sich, daher prüft die IT sie."},
    "reason_missing": {"en": "More information is needed about {facts}, so IT will set the priority.",
                       "de": "Es fehlen Angaben dazu, {facts}; daher legt die IT die Priorität fest."},
    "reason_other": {"en": "IT will set the priority.", "de": "Die IT legt die Priorität fest."},
    "missing_case_type": {"en": "whether something is broken or it is a request",
                          "de": "ob etwas defekt ist oder es sich um eine Anfrage handelt"},
    "missing_impact": {"en": "who is affected", "de": "wer betroffen ist"},
    "missing_urgency": {"en": "how much it disrupts work", "de": "wie stark die Arbeit beeinträchtigt ist"},
    "missing_suspected_active_compromise": {
        "en": "whether someone else may be using your device or account",
        "de": "ob jemand anderes Ihr Gerät oder Konto benutzen könnte"},
    "missing_critical_service_outage_no_workaround": {
        "en": "whether a critical service is completely down with no other way to work",
        "de": "ob ein kritischer Dienst vollständig ausgefallen ist, ohne andere Möglichkeit zu arbeiten"},
    "missing_serious_multi_user_disruption": {
        "en": "whether several people are seriously affected",
        "de": "ob mehrere Personen stark betroffen sind"},
    "missing_critical_business_task_blocked": {
        "en": "whether a critical business task is blocked",
        "de": "ob eine kritische Geschäftsaufgabe blockiert ist"},
    "use_id": {"en": "Use this ID to ask the assistant for the ticket status.",
               "de": "Mit dieser ID können Sie den Assistenten nach dem Ticketstatus fragen."},

    # Demo app (app/demo_app.py): IT sign-in and the view switch
    "it_sign_in": {"en": "IT staff sign-in (demo)", "de": "Anmeldung für IT-Mitarbeitende (Demo)"},
    "it_password": {"en": "IT demo password", "de": "IT-Demo-Passwort"},
    "sign_in": {"en": "Sign in", "de": "Anmelden"},
    "sign_out": {"en": "Sign out", "de": "Abmelden"},
    "wrong_password": {"en": "Wrong password.", "de": "Falsches Passwort."},
    "sign_in_off": {"en": "IT sign-in is not set up on this server.",
                    "de": "Die IT-Anmeldung ist auf diesem Server nicht eingerichtet."},
    "sign_in_broken": {"en": "IT sign-in is not set up correctly on this server.",
                       "de": "Die IT-Anmeldung ist auf diesem Server nicht richtig eingerichtet."},
    "signed_in_it": {"en": "Signed in as IT (demo).", "de": "Als IT angemeldet (Demo)."},
    "view": {"en": "View", "de": "Ansicht"},
    "view_employee": {"en": "Employee", "de": "Mitarbeitende"},
    "view_it": {"en": "IT", "de": "IT"},

    # Support office beside the chat (support_office.py): one desk per real workflow step
    "brand_line": {"en": "Rheinbridge IT Solutions · Support desk", "de": "Rheinbridge IT Solutions · Support-Desk"},
    "office_title": {"en": "Support office", "de": "Support-Büro"},
    "office_lead": {"en": "Someone gets to work when your question or ticket really reaches their desk.",
                    "de": "Jemand legt los, wenn Ihre Frage oder Ihr Ticket wirklich an seinem Platz ankommt."},
    "desk_screenshot": {"en": "Read screenshot", "de": "Screenshot lesen"},
    "desk_guide": {"en": "Find guide", "de": "Anleitung finden"},
    "desk_it": {"en": "IT", "de": "IT"},
    "office_badge_idle": {"en": "Waiting", "de": "Wartet"},
    "office_badge_active": {"en": "Working", "de": "In Arbeit"},
    "office_badge_done": {"en": "Done", "de": "Erledigt"},
    "office_idle": {"en": "Nothing to do yet.", "de": "Noch nichts zu tun."},
    "office_scene": {"en": "Office scene", "de": "Büroszene"},
    "office_rag_searching": {"en": "Searching the guides for your question…",
                             "de": "Durchsucht die Anleitungen nach Ihrer Frage …"},
    "office_rag_answered": {"en": "Answer ready. Sources cited: {count}.",
                            "de": "Antwort fertig. Zitierte Quellen: {count}."},
    "office_rag_failed": {"en": "The guide search did not finish.",
                          "de": "Die Suche in den Anleitungen wurde nicht abgeschlossen."},
    "office_read_codes": {"en": "Screenshots read: {count}. Error code: {codes}.",
                          "de": "Gelesene Screenshots: {count}. Fehlercode: {codes}."},
    "office_read_no_code": {"en": "Screenshots read: {count}. No error code found.",
                            "de": "Gelesene Screenshots: {count}. Kein Fehlercode gefunden."},
    "office_read_failed": {"en": "Could not read the screenshot.", "de": "Der Screenshot konnte nicht gelesen werden."},
    "office_guide_found": {"en": "Approved guide {section}, version {version}, for {code}.",
                           "de": "Freigegebene Anleitung {section}, Version {version}, für {code}."},
    "office_guide_none": {"en": "No approved guide for {codes}.", "de": "Keine freigegebene Anleitung für {codes}."},
    "office_ticket_priority": {"en": "{ticket_id} received with priority {priority}.",
                               "de": "{ticket_id} mit Priorität {priority} eingegangen."},
    "office_ticket_pending": {"en": "{ticket_id} received; IT sets the priority.",
                              "de": "{ticket_id} eingegangen; die IT legt die Priorität fest."},
    "office_ticket_tried": {"en": "{ticket_id} received with priority {priority} and the step you tried.",
                            "de": "{ticket_id} mit Priorität {priority} und Ihrem versuchten Schritt eingegangen."},
    "office_ticket_pending_tried": {
        "en": "{ticket_id} received with the step you tried; IT sets the priority.",
        "de": "{ticket_id} mit Ihrem versuchten Schritt eingegangen; die IT legt die Priorität fest."},
}

# The priority questions: German text per question and per stable answer label.
QUESTION_DE = {
    "prio_case_type": ("Ist etwas defekt oder funktioniert nicht wie vorgesehen?", ""),
    "prio_impact": ("Wer ist betroffen?", ""),
    "prio_urgency": ("Wie stark beeinträchtigt es die Arbeit?", ""),
    "prio_compromise": ("Vermuten Sie, dass gerade jemand anderes Ihr Gerät oder Konto benutzt?",
                        "Zum Beispiel: Das Gerät handelt von selbst, oder Dateien werden plötzlich umbenannt "
                        "oder verschlüsselt."),
    "prio_outage": ("Ist ein kritischer Dienst vollständig nicht verfügbar, ohne andere Möglichkeit, die Arbeit "
                    "zu erledigen?",
                    "Nur wenn der ganze Dienst ausgefallen ist, nicht wenn er langsam ist oder ab und zu ausfällt."),
    "prio_multi_user": ("Sind mehrere Personen stark betroffen, während der Betrieb weiterlaufen kann?", ""),
    "prio_business_task": ("Ist eine kritische Geschäftsaufgabe blockiert, ohne andere Möglichkeit, sie zu "
                           "erledigen – auch wenn nur Sie betroffen sind?",
                           "Zum Beispiel: eine gesetzliche Frist oder eine Frist der Gehaltsabrechnung, die sich "
                           "anders nicht einhalten lässt."),
}
ANSWER_DE = {
    "Yes, something is broken or disrupted": "Ja, etwas ist defekt oder gestört",
    "No, this is a question or a request": "Nein, es ist eine Frage oder eine Anfrage",
    "Only me": "Nur ich",
    "Several people or a team": "Mehrere Personen oder ein Team",
    "The whole company": "Das ganze Unternehmen",
    "My work is seriously disrupted, or it cannot wait": "Meine Arbeit ist stark beeinträchtigt, oder es kann nicht warten",
    "I can keep working, and it can wait": "Ich kann weiterarbeiten, und es kann warten",
    "Yes": "Ja",
    "No": "Nein",
    form.UNKNOWN: "Unbekannt",
}

for _q in form.QUESTIONS:
    _label_de, _help_de = QUESTION_DE[_q.key]
    TEXT[f"{_q.key}_label"] = {"en": _q.label, "de": _label_de}
    TEXT[f"{_q.key}_help"] = {"en": _q.help, "de": _help_de}
    for _answer in _q.labels:
        TEXT[f"answer:{_answer}"] = {"en": _answer, "de": ANSWER_DE[_answer]}


def t(key, lang, **values):
    """The text for key in lang (English if lang is unknown), with {placeholders} filled."""
    entry = TEXT[key]
    text = entry.get(lang, entry[DEFAULT_LANGUAGE])
    return text.format(**values) if values else text


def department_label(code, lang):
    """The label for a stored department code (ticket_store.DEPARTMENTS)."""
    return t(f"department_{code}", lang)


def translate_answer(answer, lang):
    """Display label for a stable (English) answer label."""
    return t(f"answer:{answer}", lang)


def pending_reason(result, lang):
    """Plain-language reason why the classifier set no priority."""
    if result.get("conflicts"):
        return t("reason_conflict", lang)
    missing = [t(f"missing_{field}", lang) if f"missing_{field}" in TEXT else field
               for field in result.get("missing_fields") or []]
    if missing:
        joined = missing[0] if len(missing) == 1 else (
            ", ".join(missing[:-1]) + t("and", lang) + missing[-1])
        return t("reason_missing", lang, facts=joined)
    return t("reason_other", lang)
