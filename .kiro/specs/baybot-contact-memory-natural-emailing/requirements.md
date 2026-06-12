# Requirements Document

## Introduction

This document specifies three tightly integrated capability areas that extend Baybot — the local Python-based personal AI OS — with a persistent contact database, universal entity memory, natural-language email composition, enhanced calendar scheduling, and an executive-assistant layer. All capabilities run fully locally; no user data leaves the machine. The feature builds on the existing `EmailAgent`, `CalendarAgent`, `MemoryAgent`, SQLite stores, Gmail API integration, and Google Calendar API integration already present in the Baybot codebase.

The three capability areas are:

1. **Contact Memory & Natural Emailing** — a persistent, self-learning contact database with alias resolution and LLM-generated email composition via natural-language commands.
2. **Universal Entity Memory & Human-Centric Resolution** — a structured entity store covering people, files, projects, applications, locations, organisations, and more, with pronoun/alias resolution from conversation context.
3. **Enhanced Calendar Features** — natural-language scheduling, smart availability analysis, recurring events, goal-based time blocking, conflict detection, and a daily-briefing / executive-assistant mode.

---

## Glossary

- **Baybot**: The overall personal AI operating system described in the parent spec.
- **Contact**: A person record stored in the Contact_Store, containing at minimum a canonical name and one or more email addresses.
- **Contact_Store**: The SQLite table (`contacts`) that persists all contact records, surviving restarts, reboots, model reloads, and session expiry.
- **Alias**: An alternative name or nickname by which a contact may be addressed (e.g. "VP", "Priya", "Vishnu" all resolving to "Vishnu Priya").
- **Canonical_Name**: The primary, full display name stored for a contact (e.g. "Vishnu Priya"). Maximum 200 characters.
- **Frequency_Score**: A non-negative integer counter on a contact record that increments each time the contact is referenced in a sent email, received email, or search operation. Maximum value 9999.
- **Entity**: Any named, persistent object Baybot tracks: a person, file, folder, project, application, website, location, organisation, course, or frequent task.
- **Entity_Store**: The SQLite table (`entities`) that persists all entity records across sessions.
- **Entity_Category**: One of: People, Emails, Phone_Numbers, Projects, Files, Folders, Applications, Websites, Locations, Organisations, Courses, College_Contacts, Frequent_Tasks.
- **Confidence_Score**: A real-valued weight (0.0–1.0) on an entity record that increases on each successful use and decreases on each correction.
- **Resolver**: The component responsible for mapping a natural-language name, alias, or pronoun to a canonical Contact or Entity record.
- **Email_Agent**: The existing Baybot agent responsible for composing and sending Gmail messages.
- **Calendar_Agent**: The existing Baybot agent responsible for reading and managing Google Calendar events.
- **Memory_Agent**: The existing Baybot agent responsible for storing and retrieving general memories.
- **Command_Parser**: The existing NLP component in `baybot/nlp/command_parser.py` that classifies user instructions into typed intents.
- **Confirmation_Gate**: The existing Baybot mechanism that requires explicit user approval before any high-risk action executes.
- **LLM**: The local large language model served via Ollama (default: llama3.2:3b or user-configured model).
- **Availability_Window**: A contiguous free time slot in the user's calendar with no overlapping events.
- **Recurrence_Rule**: A specification for a repeating event: frequency (daily/weekly/monthly/custom), interval, and optional end condition.
- **Study_Block**: A calendar event created by Baybot to allocate focused study or work time toward a user-stated goal. Title format: "[Goal topic] – Study Block".
- **Daily_Briefing**: A structured summary delivered by Baybot containing upcoming events, reminders, deadlines, and free slots.
- **Executive_Mode**: An on-demand mode in which Baybot analyses the current week and proposes an optimised schedule.
- **Drive_Agent**: The existing Baybot agent responsible for listing and retrieving Google Drive documents.
- **Orchestrator**: The central routing component that receives user intent and delegates to the appropriate agent.
- **Audit_Log**: The file at `~/.baybot/logs/audit.log` where all agent actions are persisted.
- **Working_Hours**: The configured daily time range within which Availability_Windows are computed (default 08:00–22:00, configurable per user).

---

## Requirements

---

### Requirement 1: Persistent Contact Store

**User Story:** As a user, I want Baybot to maintain a permanent contact database so that I never have to re-enter the same person's details and my contacts survive restarts, reboots, and session changes.

#### Acceptance Criteria

1. THE Contact_Store SHALL persist contact records in the existing SQLite database at `~/.baybot/db/memory.sqlite`, in a dedicated `contacts` table, and SHALL survive process restarts, OS reboots, model reloads, and session expiry without data loss.
2. THE Contact_Store SHALL store, for each contact: a unique UUID contact ID, Canonical_Name (max 200 chars), one or more email addresses (max 254 chars each, validated as `local-part@domain.tld` format), zero or more Alias values (max 100 chars each, max 20 aliases per contact), organisation (max 200 chars, optional), Frequency_Score (non-negative integer, max 9999), and last-interaction timestamp (ISO 8601).
3. WHEN the user issues a command matching the pattern "Remember that [name]'s email is [address]" or equivalent natural-language form, THE Contact_Store SHALL create or update the matching contact record and SHALL respond with "Saved: [Canonical_Name] → [address]".
4. WHEN the user issues a command matching "Update [name]'s email to [address]" or equivalent, THE Contact_Store SHALL update the primary email field for the resolved contact and SHALL respond with "Updated [Canonical_Name]'s email to [address]".
5. IF the user issues a command to add or update a contact with an email address that does not match `local-part@domain.tld` format, THEN THE Contact_Store SHALL reject the record and respond with "Invalid email address: [address]. Please provide a valid email."
6. THE Contact_Store SHALL NOT delete a contact record unless the user issues an explicit deletion command using the exact phrases "Delete contact [name]", "Remove [name] from contacts", or "Forget contact [name]".
7. WHEN the user issues an explicit contact-deletion command, THE Confirmation_Gate SHALL display "This will permanently delete [Canonical_Name] and all their data. Proceed? (Y/N)" and SHALL remove the record only if the user responds with "Y" or equivalent affirmative.
8. WHEN the user issues "Export contacts to [path]" or equivalent, THE Contact_Store SHALL write all contact records as a JSON array to the specified file path and SHALL respond with "Exported [N] contacts to [path]".

---

### Requirement 2: Contact Learning from Sent Emails

**User Story:** As a user, I want Baybot to automatically learn new contacts when I send emails to unknown addresses so that my contact database grows without manual effort.

#### Acceptance Criteria

1. WHEN the Email_Agent is about to send an email to an address not present in the Contact_Store, THE Email_Agent SHALL pause and ask the user "I don't know [address] yet. What name should I save for them? (or say 'skip' to send without saving)" before composing or sending.
2. WHEN the user provides a name in response to the learning prompt, THE Contact_Store SHALL store a new contact record with that Canonical_Name, the email address, and an initial Frequency_Score of 1 BEFORE THE Email_Agent sends the message.
3. IF the user responds with "skip", "no", "don't save", or equivalent dismissal to the learning prompt, THEN THE Email_Agent SHALL proceed to send the email without creating any contact record.
4. IF the user provides a name that contains only whitespace or fewer than 2 characters in response to the learning prompt, THEN THE Email_Agent SHALL re-ask the prompt once before treating the second non-answer as a "skip".
5. WHEN an email is successfully sent to a known contact, THE Contact_Store SHALL increment the Frequency_Score for that contact by 1 and update the last-interaction timestamp to the current UTC time.

---

### Requirement 3: Natural-Language Email Composition

**User Story:** As a user, I want to compose and send emails using plain-language instructions like "Send a mail about Tamil Nadu to Vishnu Priya" so that I can communicate without thinking about email addresses or writing subject lines.

#### Acceptance Criteria

1. WHEN the user issues a natural-language send command containing a recipient name or alias (rather than a raw email address), THE Resolver SHALL look up the name in the Contact_Store and return the canonical email address BEFORE THE Email_Agent begins composing.
2. WHEN the Resolver identifies exactly one contact matching the supplied name or alias, THE LLM SHALL generate a complete email subject (max 100 chars) and body (max 2000 chars) based on the topic extracted from the user's instruction, without prompting the user for more detail.
3. WHEN the LLM has generated the email subject and body, THE Email_Agent SHALL display:
   ```
   To: [Canonical_Name] <[email]>
   Subject: [subject]
   Body: [first 200 characters]...
   Send? (Y/N)
   ```
4. WHEN the user confirms with "Y", "yes", "send it", or equivalent affirmative, THE Confirmation_Gate SHALL approve the action and THE Email_Agent SHALL transmit the message via the Gmail API within 10 seconds.
5. WHEN the user declines with "N", "no", "cancel", or equivalent negative, THE Email_Agent SHALL respond "Draft discarded." without sending any message.
6. WHEN the send command includes a local file path (e.g. "send the report at E:\docs\report.pdf to Vishnu Priya"), THE Email_Agent SHALL verify the file exists at that path before composing; IF the file does not exist, THE Email_Agent SHALL respond "File not found: [path]. Please check the path and try again." without composing or sending.

---

### Requirement 4: Alias and Multi-Name Resolution

**User Story:** As a user, I want to address contacts by any of their nicknames or short forms so that I don't have to remember the exact name stored in the system.

#### Acceptance Criteria

1. THE Contact_Store SHALL store zero or more Alias values per contact (max 20 aliases, max 100 chars each), in addition to the Canonical_Name.
2. WHEN the Resolver receives a name string, THE Resolver SHALL first attempt an exact case-insensitive match against Canonical_Name and all Alias values; IF no exact match is found, THE Resolver SHALL attempt a partial (prefix or substring) match and return the highest-scoring contact.
3. WHEN the user issues a command such as "Add alias VP for Vishnu Priya" or "Also know [name] as [alias]", THE Contact_Store SHALL append the alias to the matching contact and respond with "Added alias '[alias]' to [Canonical_Name]"; IF the contact is not found, THE Contact_Store SHALL respond "Contact '[name]' not found."
4. IF the user issues an alias-add command where the alias is already assigned to a different contact, THE Contact_Store SHALL respond "Alias '[alias]' is already used by [other Canonical_Name]. Remove it from there first?"
5. THE Contact_Store SHALL treat name matching as case-insensitive and accent-insensitive (e.g. "Priya" matches "priya" and "Príya") for both Canonical_Name and Alias comparisons.

---

### Requirement 5: Ambiguous Contact Resolution

**User Story:** As a user, I want Baybot to ask me which person I mean when a name matches multiple contacts so that the wrong person never receives my emails.

#### Acceptance Criteria

1. WHEN the Resolver finds more than one contact matching the supplied name or alias, THE Resolver SHALL present a numbered disambiguation list of all matching contacts (showing Canonical_Name and primary email address) and ask "Which [name] do you mean? Reply with the number."
2. WHEN the user selects a valid number from the disambiguation list, THE Resolver SHALL proceed with the selected contact for the pending action.
3. IF the user enters an invalid number (out of range or non-numeric) in response to the disambiguation prompt, THE Resolver SHALL re-display the list once with the message "Invalid selection. Please enter a number from the list." and wait for a second response; IF the second response is also invalid, THE Resolver SHALL cancel the pending action.
4. IF the user responds with a keyword such as "cancel", "stop", "none", or submits empty input to the disambiguation prompt, THEN THE Resolver SHALL cancel the pending action and respond "Action cancelled."
5. WHEN the user selects a contact during disambiguation, THE Contact_Store SHALL increment that contact's Frequency_Score by 1 to record the interaction signal.

---

### Requirement 6: Auto-Suggested Contact Ranking

**User Story:** As a user, I want Baybot to suggest the most likely contact when I start typing a name so that I can confirm quickly without typing the full name.

#### Acceptance Criteria

1. WHEN the user provides a partial name or prefix (minimum 2 characters) in a send command, THE Resolver SHALL perform a case-insensitive left-anchored prefix match against all Canonical_Name and Alias values, and rank matching contacts by a combined score: `0.7 × Frequency_Score + 0.3 × recency_score`, where `recency_score = max(0, 1 - days_since_last_interaction / 30)`.
2. WHEN one or more prefix-matching contacts are found, THE Resolver SHALL display the top candidate as "Did you mean [Canonical_Name] ([email])? (Y/N or enter a number for other options)" and list up to 5 alternatives numbered below it.
3. WHEN the user confirms with "Y" or equivalent, THE Resolver SHALL proceed with the top-ranked candidate.
4. IF no contacts match the supplied prefix, THE Resolver SHALL respond "No contacts found matching '[prefix]'. Add a new contact or check the spelling." and cancel the pending action.
5. WHEN a contact is resolved via ranked suggestion and subsequently used in a sent email, received-email lookup, or explicit search, THE Contact_Store SHALL increment that contact's Frequency_Score by 1.

---

### Requirement 7: Contact CRUD Commands

**User Story:** As a user, I want to manage my contact book through natural-language commands so that I can add, update, and query contacts without editing any files.

#### Acceptance Criteria

1. WHEN the user issues "Show contacts" or "List contacts", THE Contact_Store SHALL return all stored contacts sorted by Frequency_Score descending, displaying Canonical_Name, primary email address, and Frequency_Score for each contact; IF no contacts exist, THE Contact_Store SHALL respond "No contacts saved yet."
2. WHEN the user issues "Find contact [name]" or "Who is [name]?", THE Contact_Store SHALL return the full record for the resolved contact: Canonical_Name, all email addresses, all aliases, organisation, and last-interaction date formatted as "DD MMM YYYY"; IF the contact is not found, THE Contact_Store SHALL respond "No contact found for '[name]'."
3. WHEN the user issues "Remember that [name]'s email is [address]", THE Contact_Store SHALL check if a contact matching [name] already exists: IF no match, create a new contact and respond "Saved new contact: [name] → [address]"; IF exactly one match, add [address] to that contact's email list and respond "Added [address] to [Canonical_Name]"; IF multiple matches, invoke the disambiguation flow before upserting.
4. WHEN the user issues "Update [name]'s email to [new address]", THE Contact_Store SHALL validate [new address] format, resolve [name] to a single contact, replace the primary email address, and respond "Updated [Canonical_Name]'s primary email to [new address]"; IF validation fails, respond with the invalid-email error from Requirement 1, AC5.
5. WHEN the user issues "Remove alias [alias] from [name]", THE Contact_Store SHALL delete the specified alias from the matching contact and respond "Removed alias '[alias]' from [Canonical_Name]"; IF the alias is not found on that contact, respond "Alias '[alias]' not found on [Canonical_Name]."

---

### Requirement 8: Contact Frequency Scoring on Received Email

**User Story:** As a user, I want Baybot to automatically increase the relevance score of contacts I frequently exchange emails with so that the most important people always surface first.

#### Acceptance Criteria

1. WHEN the Email_Agent retrieves the inbox and a message sender's email address exactly matches (case-insensitive) a stored contact's email address, THE Contact_Store SHALL increment the Frequency_Score for that contact by 1 and update the last-interaction timestamp; a single inbox retrieval operation SHALL increment the score at most once per unique sender address regardless of how many messages from that sender are returned.
2. WHEN the Email_Agent performs a search and a result's sender email address exactly matches (case-insensitive) a stored contact's email address, THE Contact_Store SHALL increment the Frequency_Score for that contact by 1; a single search operation SHALL increment the score at most once per unique sender address.
3. IF incrementing Frequency_Score would exceed the maximum value of 9999, THE Contact_Store SHALL leave the score at 9999 without raising an error.
4. THE Frequency_Score for any contact SHALL never be decremented by automated operations; only explicit user deletion of the contact record removes the score.

---

### Requirement 9: Universal Entity Store

**User Story:** As a user, I want Baybot to remember not just people but also files, projects, applications, locations, organisations, and other named things I interact with so that I can refer to them naturally in future commands.

#### Acceptance Criteria

1. THE Entity_Store SHALL persist entity records in the SQLite database at `~/.baybot/db/memory.sqlite` in a dedicated `entities` table that survives all process restarts and session changes.
2. THE Entity_Store SHALL support the following Entity_Category values: People, Emails, Phone_Numbers, Projects, Files, Folders, Applications, Websites, Locations, Organisations, Courses, College_Contacts, Frequent_Tasks.
3. WHEN Baybot encounters an unknown named entity in a user command (e.g. an unrecognised file name, project name, or location), THE Orchestrator SHALL ask the user "I don't know '[entity_name]'. What is it?" and, upon receiving a non-empty response, store a new entity record with the user's response as the `detail` field and an initial Confidence_Score of 0.5; IF a command contains multiple unknown entities, THE Orchestrator SHALL prompt for each one individually in the order they appear.
4. WHEN an entity is successfully used in an action and the executing agent returns a success status, THE Entity_Store SHALL increment the Confidence_Score for that entity by 0.1, capped at 1.0.
5. WHEN an entity resolution is corrected by the user (user selects a different entity from a disambiguation list), THE Entity_Store SHALL decrement the Confidence_Score of the incorrectly suggested entity by 0.1, with a minimum of 0.0.
6. THE Entity_Store SHALL NOT delete an entity record unless the user issues an explicit deletion command using the phrases "Delete [name]", "Forget [name]", or "Remove [name] from memory"; WHEN such a command is received, THE Confirmation_Gate SHALL display "This will permanently delete the entity '[name]'. Proceed? (Y/N)" and SHALL remove the record only on "Y".

---

### Requirement 10: Smart File Discovery and Entity Caching

**User Story:** As a user, I want Baybot to locate files on my machine by name and remember where it found them so that future references to the same file are instant.

#### Acceptance Criteria

1. WHEN the user references a file by name and no matching File entity exists in the Entity_Store, THE Orchestrator SHALL search the following directories in order: Desktop, Downloads, Documents, Google Drive local sync folder (if configured), and the system Recent Files list; the search SHALL be case-insensitive and match any file whose name contains the user's search string.
2. WHEN exactly one file is located during discovery, THE Entity_Store SHALL store the full absolute path as a File entity with a Confidence_Score of 0.8 and respond with "Found: [filename] at [path]. Remembered for next time."
3. IF no file is found across all search locations, THE Orchestrator SHALL respond "I couldn't find '[filename]' anywhere. Please provide the full path:" and, if the user supplies a valid path, store it as a File entity with Confidence_Score 0.5.
4. WHEN more than one file matches the search name, THE Resolver SHALL present a numbered disambiguation list (max 10 results, with a note "and [N] more" if over 10) showing file name and full path, and ask the user to select one.
5. WHEN a File entity's stored path no longer exists on disk, THE Entity_Store SHALL mark the entity as `stale=true` and, the next time the entity is referenced, prompt "The file '[name]' can no longer be found at [old_path]. Please provide the new path:" before proceeding.

---

### Requirement 11: Pronoun and Contextual Reference Resolution

**User Story:** As a user, I want to say things like "Send her the notes" or "Open it" and have Baybot understand who or what I'm referring to from the conversation context.

#### Acceptance Criteria

1. THE Resolver SHALL maintain a session-scoped reference stack per Entity_Category, updated after every successful entity resolution; the session begins with the first user command and ends when the Baybot process terminates or the user issues "New session" or "Reset context".
2. WHEN the user's command contains a pronoun or definite reference (e.g. "her", "him", "them", "it", "the file", "that project", "that person"), THE Resolver SHALL map the pronoun to the appropriate Entity_Category and resolve it to the most recently referenced entity of that category from the session reference stack.
3. WHEN a pronoun resolves to exactly one entity, THE Resolver SHALL display "Resolved '[pronoun]' → [Canonical_Name] ([detail])" and proceed with the action.
4. IF the pronoun cannot be resolved because the reference stack for that category is empty, THEN THE Resolver SHALL ask the user "Who or what did you mean by '[pronoun]'?" before proceeding.
5. WHEN the user corrects a pronoun resolution with "No, I meant [name]" or "Wrong, use [name]", THE Resolver SHALL update the reference stack with the corrected entity and retry the original action with the corrected entity; IF the corrected name also cannot be resolved, THE Resolver SHALL treat it as an unknown entity per Requirement 9, AC3.

---

### Requirement 12: Confirmation Workflow for Entity-Resolved Actions

**User Story:** As a user, I want Baybot to show me exactly which person, file, or project it resolved before doing anything with it so that I can catch wrong resolutions before any action is taken.

#### Acceptance Criteria

1. WHEN any action involves a Contact or Entity resolved by the Resolver, THE Orchestrator SHALL display "Resolved '[user input]' → [Canonical_Name] ([detail])" where [detail] is: the primary email address for People/Contacts, the full file path for Files, the URL or path for Projects/Applications, and the address for Locations; this line SHALL appear BEFORE any action is executed.
2. WHEN the user responds "N", "wrong", "incorrect", or "not that one" to the resolution confirmation: IF multiple candidates exist for the input, THE Resolver SHALL present the disambiguation list; IF only one candidate was found, THE Resolver SHALL ask "Then who or what did you mean by '[input]'?" and wait for a corrected name.
3. IF the user provides an unrecognised response to the resolution confirmation (neither a clear "Y" nor a clear "N/wrong"), THE Orchestrator SHALL re-display the confirmation prompt once with "Please respond Y to confirm or N to change."; IF the second response is also unrecognised, THE Orchestrator SHALL cancel the pending action.
4. THE Confirmation_Gate SHALL require an additional explicit "Y/N" confirmation specifically for send_email and external_submit actions, displayed AFTER the entity resolution confirmation and BEFORE execution.

---

### Requirement 13: Natural-Language Event Scheduling with Contact Integration

**User Story:** As a user, I want to schedule events using plain language like "Schedule a project review with Vishnu Priya tomorrow at 4 PM" and have Baybot resolve the contact and create the event automatically.

#### Acceptance Criteria

1. WHEN the user issues a scheduling command containing one or more attendee names, THE Resolver SHALL resolve each name against the Contact_Store BEFORE THE Calendar_Agent begins event construction; IF the same name matches multiple contacts, THE Resolver SHALL invoke the disambiguation flow (Requirement 5) for that name before proceeding.
2. WHEN all attendee names are successfully resolved, THE Calendar_Agent SHALL construct the event with resolved contacts listed in the description as "Attendees: [name1] <[email1]>, [name2] <[email2]>" and SHALL display a preview: title, start time, end time, and attendee list, then ask "Create this event? (Y/N)".
3. WHEN the user approves the event preview, THE Confirmation_Gate SHALL approve the action and THE Calendar_Agent SHALL submit the event to the Google Calendar API; IF the Google Calendar API returns an error, THE Calendar_Agent SHALL respond "Calendar event could not be created: [error message]. Please try again."
4. IF any attendee name cannot be resolved after disambiguation, THEN THE Calendar_Agent SHALL ask "I couldn't find '[name]' in your contacts. Who are they?" and apply the contact-learning flow (Requirement 2) before continuing event construction.
5. WHEN an event is successfully created involving one or more resolved contacts, THE Contact_Store SHALL increment the Frequency_Score for each resolved contact by 1.

---

### Requirement 14: Smart Availability Analysis

**User Story:** As a user, I want to ask "When am I free tomorrow?" or "Find a 2-hour slot this week" and get a direct answer from my calendar data.

#### Acceptance Criteria

1. WHEN the user asks for free time on a specific date, THE Calendar_Agent SHALL retrieve all events for that date from the Google Calendar API, compute the complement of the busy intervals within the user's configured Working_Hours (default 08:00–22:00), and return a list of Availability_Windows sorted by start time.
2. WHEN the user asks for a slot of a specific duration (e.g. "a 2-hour slot"), THE Calendar_Agent SHALL return only Availability_Windows whose length is greater than or equal to the requested duration.
3. WHEN no Availability_Window of the requested duration exists within the specified day, THE Calendar_Agent SHALL respond "No free slot of that length on [date]. Want me to check the next 3 working days?" and, if the user confirms, repeat the analysis for each of the next 3 working days.
4. THE Calendar_Agent SHALL express Availability_Windows in human-readable form: "3:00 PM – 5:30 PM (2.5 hours free)" rather than ISO timestamps.
5. IF the Google Calendar API is unreachable, THE Calendar_Agent SHALL respond "Google Calendar is not available right now. Showing cached data — results may be outdated." and use the most recently cached event list.

---

### Requirement 15: Conversational Rescheduling

**User Story:** As a user, I want to move or reschedule events using natural language like "Move today's AI meeting to Friday" so that I don't need to open Google Calendar.

#### Acceptance Criteria

1. WHEN the user issues a rescheduling command naming an existing event, THE Calendar_Agent SHALL search events within a 30-day window centred on the implied source date, match events by case-insensitive substring of the event title, and return the best match.
2. WHEN a matching event is found, THE Calendar_Agent SHALL compute the new start and end times by applying the time delta implied by the user's instruction while preserving the original event duration, and SHALL display: "Move '[title]' from [old start] to [new start]? (Y/N)".
3. WHEN the user approves, THE Confirmation_Gate SHALL approve the action and THE Calendar_Agent SHALL update the event via the Google Calendar API; IF the API returns an error, THE Calendar_Agent SHALL respond "Could not update the event: [error message]."
4. WHEN more than one event matches the keyword within the search window, THE Calendar_Agent SHALL present a numbered disambiguation list of up to 5 matches (title and start time) before proceeding.
5. IF the proposed new time conflicts with an existing event, THEN THE Calendar_Agent SHALL respond "Conflict: '[conflicting title]' is already scheduled at [conflict start]–[conflict end]. Proceed anyway, pick a different time, or cancel?" and wait for the user's choice before continuing.

---

### Requirement 16: Reminder System with Recurrence

**User Story:** As a user, I want to set reminders with recurrence patterns like "Gym every day at 6 AM" or "Remind me to submit my report every Friday at 5 PM" so that important habits and deadlines are never missed.

#### Acceptance Criteria

1. WHEN the user issues a reminder command, THE Calendar_Agent SHALL parse the reminder text, time, and Recurrence_Rule from the instruction, validate that the parsed time is a valid future datetime and the Recurrence_Rule is one of the supported frequencies, and create a corresponding Google Calendar event with the appropriate RRULE recurrence data.
2. THE Calendar_Agent SHALL support the following Recurrence_Rule frequencies: one-time, daily (RRULE:FREQ=DAILY), weekly (RRULE:FREQ=WEEKLY), monthly (RRULE:FREQ=MONTHLY), and custom (RRULE:FREQ=DAILY;INTERVAL=N where N is a positive integer).
3. WHEN a reminder event's start time is within the configured calendar lead time (default 10 minutes), THE Baybot notification system SHALL deliver a desktop notification with the reminder text as the notification body.
4. WHEN the user asks "Show my reminders", THE Calendar_Agent SHALL list all recurring calendar events whose description contains "Created by Baybot" in the next 7 days, showing: title, next occurrence time (formatted "DDD DD MMM HH:MM"), and recurrence pattern in plain English (e.g. "every day", "every Monday").
5. WHEN the user asks to cancel a reminder by name, THE Confirmation_Gate SHALL display "This will delete the entire '[title]' reminder series. Proceed? (Y/N)" and, upon confirmation, delete the full recurring event series from Google Calendar.

---

### Requirement 17: Goal-Based Study and Work Block Scheduling

**User Story:** As a user, I want to tell Baybot "I want to study AWS for 5 hours this week" and have it automatically block out time on my calendar around my existing events.

#### Acceptance Criteria

1. WHEN the user states a time-based goal (e.g. "study [topic] for [N] hours this week/by [date]"), THE Calendar_Agent SHALL retrieve all events for the target period from the Google Calendar API, compute available Availability_Windows within Working_Hours (default 08:00–22:00), and propose a set of Study_Blocks that collectively sum to exactly the requested duration (or the maximum achievable, per AC5).
2. THE Calendar_Agent SHALL distribute Study_Blocks as individual events of 1–2 hours each, spread as evenly as possible across the available days within the target period; no more than 2 Study_Blocks SHALL be proposed on any single day.
3. WHEN Study_Blocks are proposed, THE Calendar_Agent SHALL display the complete proposed schedule (one block per line: "[Day DD MMM] [HH:MM]–[HH:MM]") and ask "Create these [N] study blocks? (Y/N)".
4. WHEN the user confirms, THE Calendar_Agent SHALL create all proposed Study_Blocks as separate Google Calendar events titled "[Goal topic] – Study Block" with the description "Created by Baybot".
5. IF the total available time in the target period is less than the requested duration, THEN THE Calendar_Agent SHALL respond "Only [X] hours are available in that period (you requested [N] hours). Here's the maximum schedule I can create:" and propose Study_Blocks covering the available time before asking for confirmation.

---

### Requirement 18: Calendar and Email Integration (Invite Sending)

**User Story:** As a user, I want to schedule a meeting and send an email invite to the attendees in a single command so that I don't have to perform two separate actions.

#### Acceptance Criteria

1. WHEN the user issues a command that combines scheduling and invitation (e.g. "Schedule a meeting with Vishnu Priya on Thursday and send an invite"), THE Calendar_Agent SHALL first construct the event (using the contact-integration flow from Requirement 13) and then pass the resolved attendee email, event title, date, and time to THE Email_Agent for invitation composition.
2. THE Email_Agent SHALL compose the invitation email using the LLM, including: event title, date and time in human-readable format, and a brief 1–2 sentence description, and SHALL display the full preview (To, Subject, first 200 chars of body) before the Confirmation_Gate prompts for approval.
3. WHEN the user approves the combined action, THE Confirmation_Gate SHALL issue a single approval covering both the calendar creation and the email send; THE Orchestrator SHALL execute calendar creation first, then email send, and SHALL report the result of each step independently.
4. IF the email send fails after the calendar event has been successfully created, THEN THE Calendar_Agent SHALL retain the created event, and THE Email_Agent SHALL respond "Meeting created, but the invite email failed to send. Try 'send invite for [title]' to retry."

---

### Requirement 19: Calendar and Drive Integration

**User Story:** As a user, I want to attach a Google Drive document to a calendar event so that meeting materials are always linked to the relevant event.

#### Acceptance Criteria

1. WHEN the user issues a scheduling command referencing a Drive document (e.g. "Schedule a review and attach the Q3 report from Drive"), THE Calendar_Agent SHALL request THE Drive_Agent to resolve the document by name and return its shareable URL before creating or updating the event.
2. WHEN the Drive document URL is obtained, THE Calendar_Agent SHALL append the URL to the event description in the format "Attachment: [document name] – [URL]" when creating or updating the event.
3. IF the Drive document cannot be found, THEN THE Calendar_Agent SHALL create the event without an attachment and respond "Event created. Note: the document '[name]' was not found in Drive and was not attached."

---

### Requirement 20: Daily Briefing

**User Story:** As a user, I want to ask "What's my day like?" and receive a single cohesive summary of my schedule, reminders, deadlines, and free time.

#### Acceptance Criteria

1. WHEN the user asks "What's my day like?", "daily briefing", or equivalent, THE Calendar_Agent SHALL retrieve all events and reminders for the current calendar day and produce a structured summary with four sections: (a) Upcoming Events (title and time), (b) Reminders Due Today, (c) Availability_Windows within Working_Hours, (d) count of unread emails from the Email_Agent.
2. THE Daily_Briefing response SHALL be delivered within 5 seconds of the user's request on the reference hardware (AMD Ryzen 3 with 12 GB RAM, CPU-only inference).
3. WHEN the Morning_Briefing scheduler fires at the user-configured time (default 07:00), THE Baybot SHALL generate and deliver the Daily_Briefing automatically via the desktop notification system and, if TTS is enabled, via speech synthesis, without the user explicitly asking.
4. THE Daily_Briefing SHALL flag any event or Study_Block that overlaps with another event using the notation "⚠ Conflict: [title 1] overlaps with [title 2] at [time]" within the Upcoming Events section.
5. IF the Google Calendar API is unreachable when the briefing is generated, THE Calendar_Agent SHALL use the most recently cached event list and prepend "⚠ Calendar data may be outdated (API unreachable)." to the briefing.

---

### Requirement 21: Executive Assistant Mode

**User Story:** As a user, I want to say "Manage my week" and have Baybot analyse my calendar, identify gaps and conflicts, and propose an optimised weekly schedule.

#### Acceptance Criteria

1. WHEN the user activates Executive_Mode with a command such as "Manage my week" or "Optimise my schedule", THE Calendar_Agent SHALL retrieve all events for the next 7 calendar days from the Google Calendar API and compute: total busy hours per day, total free hours per day (within Working_Hours), all time conflicts (events overlapping by ≥ 1 minute), and unscheduled Study_Block goals from prior requests in the current session.
2. WHEN the analysis is complete, THE Calendar_Agent SHALL present a proposed optimised schedule that: (a) resolves conflicts by suggesting the conflicting event be moved to the nearest Availability_Window of sufficient duration, (b) fills Availability_Windows of ≥ 2 hours with pending Study_Blocks, and (c) ensures at least one 30-minute Availability_Window remains free per working day as a break buffer.
3. THE Calendar_Agent SHALL present the full optimised schedule as a human-readable day-by-day list BEFORE invoking any Google Calendar API write operations.
4. WHEN the user approves the entire proposed schedule, THE Confirmation_Gate SHALL require a single "Y/N" confirmation covering all changes; upon "Y", THE Calendar_Agent SHALL apply all event creations and updates in sequence.
5. WHEN the user approves only part of the proposed schedule (e.g. "Accept items 1, 3, and 5"), THE Calendar_Agent SHALL apply only the numbered items the user approved and discard the rest, confirming "Applied [N] of [total] proposed changes."

---

### Requirement 22: Conflict Detection

**User Story:** As a user, I want Baybot to warn me whenever I try to schedule something that overlaps with an existing event so that double-bookings never happen silently.

#### Acceptance Criteria

1. WHEN the Calendar_Agent is about to create a new event or move an existing event, THE Calendar_Agent SHALL retrieve all events in the same time window from the Google Calendar API and detect overlaps defined as: both events share at least 1 contiguous minute within the same time range.
2. WHEN a conflict is detected, THE Calendar_Agent SHALL display: "⚠ Conflict: '[conflicting title]' is scheduled from [start] to [end]. Do you want to: (1) Proceed anyway, (2) Pick a different time, or (3) Cancel?" and wait for the user's choice.
3. IF the user chooses option 1 (proceed), THEN THE Confirmation_Gate SHALL display "Are you sure you want to double-book this time? (Y/N)" and proceed to the Google Calendar API only on "Y".
4. IF the user chooses option 2 (pick a different time), THEN THE Calendar_Agent SHALL invoke the availability analysis (Requirement 14) for the same date and present the next Availability_Window of sufficient duration.
5. IF the Google Calendar API returns an error when checking for conflicts, THE Calendar_Agent SHALL respond "Could not check for conflicts: [error]. The event was not created. Please try again."

---

### Requirement 23: Serialisation and Round-Trip Integrity for Contact and Entity Records

**User Story:** As a developer and as a user, I want Contact and Entity records to be reliably serialised to and deserialised from JSON so that exports, imports, and backups are lossless and verifiable.

#### Acceptance Criteria

1. THE Contact_Store SHALL serialise each contact record to a JSON object containing exactly: `id` (string UUID), `canonical_name` (string), `emails` (array of strings), `aliases` (array of strings), `organisation` (string or null), `frequency_score` (integer), `last_interaction` (ISO 8601 string or null).
2. THE Contact_Store SHALL deserialise a JSON object matching the above schema back into a fully populated contact record with all fields intact and correctly typed.
3. THE Entity_Store SHALL serialise each entity record to a JSON object containing exactly: `id` (string UUID), `canonical_name` (string), `category` (string, one of the Entity_Category values), `aliases` (array of strings), `detail` (string), `confidence_score` (float), `last_used` (ISO 8601 string or null), `stale` (boolean).
4. THE Entity_Store SHALL deserialise a JSON object matching the above schema back into a fully populated entity record with all fields intact and correctly typed.
5. FOR ALL valid contact records r, `deserialise(serialise(r))` SHALL produce a record equal to r in all fields (round-trip property).
6. FOR ALL valid entity records r, `deserialise(serialise(r))` SHALL produce a record equal to r in all fields (round-trip property).
7. IF a JSON object supplied for deserialisation is missing any required field (id, canonical_name, emails/category/detail as applicable), THEN the store SHALL raise a `ValidationError` with a message identifying the missing field(s), and SHALL NOT store any partial record.

---

### Requirement 24: Memory Persistence and Data Integrity

**User Story:** As a user, I want absolute confidence that contact and entity data cannot be lost due to a crash, sudden power-off, or process kill.

#### Acceptance Criteria

1. THE Contact_Store and Entity_Store SHALL enable SQLite WAL (write-ahead logging) mode by executing `PRAGMA journal_mode=WAL` immediately after opening the database connection, so that partial writes do not corrupt the database on unexpected process termination.
2. WHEN a write operation to the Contact_Store or Entity_Store fails due to a SQLite error (e.g. disk full, lock timeout), THE Orchestrator SHALL log the full error details (timestamp, operation, error message) to the Audit_Log, respond to the user with "I couldn't save that change: [brief error]. Your existing data is safe.", and leave the existing record unchanged.
3. THE Contact_Store SHALL execute all write operations (INSERT, UPDATE, DELETE) inside explicit SQLite transactions; a transaction SHALL be committed only after the complete operation succeeds, and rolled back in full on any error.
4. THE Entity_Store SHALL execute all write operations (INSERT, UPDATE, DELETE) inside explicit SQLite transactions; a transaction SHALL be committed only after the complete operation succeeds, and rolled back in full on any error.

---

### Requirement 25: Privacy Compliance for Contact and Entity Memory

**User Story:** As a user, I want contact and entity lookups to be suspended when Privacy Mode is active so that my personal data is never stored or accessed during sensitive sessions.

#### Acceptance Criteria

1. WHILE Privacy_Mode is active, THE Contact_Store SHALL reject all write operations (INSERT, UPDATE, DELETE, Frequency_Score increment) with an internal status of "suspended" and SHALL return an empty result set (not an error) for all read operations.
2. WHILE Privacy_Mode is active, THE Entity_Store SHALL reject all write operations with an internal status of "suspended" and SHALL return an empty result set for all read operations.
3. WHILE Privacy_Mode is active, THE Resolver SHALL not attempt any Contact_Store or Entity_Store lookups, and SHALL respond to the user with "Contact and entity resolution is suspended while Privacy Mode is on. Deactivate Privacy Mode to continue." for any command that would require resolution.
4. WHEN Privacy_Mode is deactivated, THE Contact_Store and Entity_Store SHALL immediately resume normal read and write operations without requiring a process restart or any additional user action.
