# Requirements Document

## Introduction

This feature set extends BayBot — a local-first personal AI operating system — with four deeply interconnected capability areas: persistent contact memory and natural-language emailing, a universal human-centric entity memory system, Google Drive intelligence, and advanced calendar scheduling. Together they turn BayBot from a command-dispatching assistant into a proactive personal operating system that remembers people, files, and events, and can act on them through natural conversation.

All new capabilities must extend the existing architecture: new SQLite-backed stores, new NLP intents in `CommandParser`, extended agents (`EmailAgent`, `CalendarAgent`, `DriveAgent`, `MemoryAgent`), and new agent types registered in the `AgentRegistry`. The existing `Orchestrator` confirmation gate, `HighRiskAction` flow, and `ActionLedger` must be reused for every irreversible action.

Gestures are explicitly **out of scope** for this feature set.

---

## Glossary

- **Contact_Store**: The new SQLite database (`contacts.db`) that persists all contact records, including names, email addresses, aliases, organization, frequency scores, and last interaction timestamps.
- **Entity_Store**: The new SQLite database (`entities.db`) that persists all universal entity records — people, files, projects, applications, locations, websites, courses, and organizations.
- **Contact_Resolver**: The component responsible for converting a name, alias, or partial name into a confirmed Contact record, including ambiguity resolution and fuzzy matching.
- **Entity_Resolver**: The component responsible for converting any natural-language reference (name, alias, pronoun, context clue) into a confirmed Entity record.
- **ContactAgent**: The new agent that manages the Contact_Store and handles all contact CRUD operations and resolution queries.
- **EntityAgent**: The new agent that manages the Entity_Store and handles universal entity resolution and learning.
- **Drive_Intelligence**: The extended DriveAgent capabilities — semantic file search, file memory nicknames, AI summaries, universal search, version management, and auto-organisation.
- **Calendar_Intelligence**: The extended CalendarAgent capabilities — smart availability, goal-based scheduling, conversational rescheduling, conflict detection, and executive assistant mode.
- **Frequency_Score**: An integer counter on a Contact or Entity record that is incremented on each interaction (email sent, entity resolved, etc.), used to rank suggestions.
- **Alias**: An alternative name for a contact or entity (e.g., "VP" resolves to "Vishnu Priya"), stored as a one-to-many relationship in the Contact_Store or Entity_Store.
- **Confirmation_Gate**: The existing `HighRiskAction` / `ConfirmationGate` flow in `baybot/orchestrator.py` that presents a preview and waits for "YES" before executing any irreversible action.
- **Session_Context**: The sliding-window conversation history (`_history` in the Orchestrator) that tracks which person, file, or entity was most recently discussed.
- **Drive_Index**: A background-maintained, searchable metadata index of Google Drive contents (file names, folder hierarchy, summaries) stored locally.
- **Universal_Search**: A cross-source file search that queries Google Drive, Desktop, Downloads, Documents, and OneDrive simultaneously and returns a unified ranked result list.
- **Daily_Briefing**: A structured morning/evening summary that aggregates calendar events, task deadlines, reminders, and free slots for the day.
- **Recurrence_Rule**: An iCalendar-compatible RRULE string (e.g., `FREQ=DAILY;BYHOUR=6`) used to define repeating reminders and events.
- **Conflict**: A calendar state where a proposed new event overlaps with an already-existing event's time window.

---

## Requirements

---

### Requirement 1: Persistent Contact Database

**User Story:** As a BayBot user, I want BayBot to maintain a persistent database of my contacts, so that I never have to re-specify email addresses after introducing a contact once.

#### Acceptance Criteria

1. THE Contact_Store SHALL persist each contact record with the fields: unique ID, full name, primary email address, list of aliases, organisation name, frequency score (integer, default 0), and last interaction timestamp.
2. THE Contact_Store SHALL survive process restarts, system reboots, model reloads, and session expiry without data loss.
3. WHEN BayBot is started, THE Contact_Store SHALL load all previously saved contact records from `contacts.db` before processing any user request.
4. WHEN a contact record is created or updated, THE Contact_Store SHALL write the change to disk within 500 ms using SQLite WAL mode.
5. THE Contact_Store SHALL enforce uniqueness on the primary email address field; duplicate email addresses SHALL be rejected with a descriptive error.

---

### Requirement 2: Contact Creation via Natural Language

**User Story:** As a BayBot user, I want to add contacts using natural language commands, so that I can build my contact list conversationally without filling in forms.

#### Acceptance Criteria

1. WHEN the user issues a command matching the pattern "Remember that [name]'s email is [email]" or "Add contact [name] → [email]", THE ContactAgent SHALL parse the name and email address, create a Contact record in the Contact_Store, and confirm the creation with the contact's name and email displayed.
2. WHEN a contact creation command is issued with a malformed or structurally invalid email address, THE ContactAgent SHALL return a descriptive error message stating the invalid address and SHALL NOT create a record.
3. WHEN a contact creation command is issued for an email address that already exists in the Contact_Store, THE ContactAgent SHALL notify the user of the existing record and ask whether to update the name instead of silently overwriting.
4. WHEN the user adds an alias using a command matching "Remember that [alias] means [existing name]" or "[alias] is [existing name]", THE ContactAgent SHALL append the alias to the existing contact's alias list without creating a duplicate record.

---

### Requirement 3: Contact Update via Natural Language

**User Story:** As a BayBot user, I want to update a contact's details using natural language, so that I can keep my contact list accurate without direct database access.

#### Acceptance Criteria

1. WHEN the user issues a command matching "Update [name]'s email to [new email]", THE ContactAgent SHALL resolve the name to an existing contact, then present a confirmation showing the old email, the new email, and the contact's name before applying the change.
2. WHEN the user confirms an update through the Confirmation_Gate, THE ContactAgent SHALL overwrite the email field in the Contact_Store and set the last interaction timestamp to the current UTC time.
3. IF a name supplied in an update command matches no contact in the Contact_Store, THEN THE ContactAgent SHALL inform the user that no matching contact was found and suggest using a contact creation command instead.

---

### Requirement 4: Unknown Contact Discovery

**User Story:** As a BayBot user, I want BayBot to ask me who an unrecognised email address belongs to when encountered, so that the contact database grows automatically during normal use.

#### Acceptance Criteria

1. WHEN an email address that does not exist in the Contact_Store appears in a user command (e.g., a send-email instruction), THE ContactAgent SHALL pause the pending action and ask the user "I don't know this contact yet. Who is [email]?" before proceeding.
2. WHEN the user responds to the unknown-contact question with a name, THE ContactAgent SHALL create a new Contact record with that name and email, then resume the originally requested action.
3. IF the user declines to identify an unknown email address, THEN THE ContactAgent SHALL allow the action to proceed using the raw email address and SHALL NOT create a Contact record.

---

### Requirement 5: Contact Name Resolution

**User Story:** As a BayBot user, I want to address people by name or alias in my commands, so that I do not need to remember or type email addresses.

#### Acceptance Criteria

1. WHEN a user command contains a person's full name (e.g., "Vishnu Priya"), THE Contact_Resolver SHALL look up the Contact_Store by name and alias, return the matching contact's primary email address, and pass it to the downstream agent (EmailAgent, CalendarAgent, etc.).
2. WHEN a user command contains an alias (e.g., "VP"), THE Contact_Resolver SHALL expand the alias to the linked Contact record's primary email address before downstream processing.
3. WHEN a name query matches more than one contact in the Contact_Store, THE Contact_Resolver SHALL pause processing and ask the user "Which [name] do you mean?" presenting the full name and organisation of each candidate, then wait for a disambiguation response before proceeding.
4. WHEN a user provides a partial name of three or more characters (e.g., "Vi…"), THE Contact_Resolver SHALL return up to five matching contacts sorted first by Frequency_Score descending, then by last interaction timestamp descending.
5. IF a name supplied in a command matches no contact in the Contact_Store and is not an email address, THEN THE Contact_Resolver SHALL inform the user that no matching contact was found and offer to create a new one.

---

### Requirement 6: Natural Language Email Commands

**User Story:** As a BayBot user, I want to send emails using natural conversational commands, so that I can communicate without writing formal instructions.

#### Acceptance Criteria

1. WHEN the user issues a command such as "Send a mail about [topic] to [name]" or "Mail [name/alias] about [topic]", THE EmailAgent SHALL resolve the name or alias through the Contact_Resolver, generate a subject and body using the LLM based on the topic, display a preview showing recipient name, email address, subject, and body, and wait for confirmation through the Confirmation_Gate before sending.
2. WHEN the user issues a command such as "Tell [name] that [message]", THE EmailAgent SHALL resolve the name through the Contact_Resolver, use the message text as the email body, generate a suitable subject using the LLM, present the preview, and wait for confirmation.
3. THE EmailAgent SHALL NOT transmit any email without first showing the recipient's full name, email address, subject line, and body preview, and receiving an explicit "YES" response through the Confirmation_Gate.
4. WHEN the user confirms sending through the Confirmation_Gate, THE EmailAgent SHALL increment the Frequency_Score of the resolved contact by 1 in the Contact_Store.
5. WHEN the LLM is unavailable during email generation, THE EmailAgent SHALL fall back to using the user's raw topic text as the subject and body, and SHALL notify the user that the LLM was unavailable so a manual draft was used.

---

### Requirement 7: Smart Contact Ranking and Auto-Suggestion

**User Story:** As a BayBot user, I want BayBot to prioritise the contacts I interact with most when suggesting or resolving names, so that frequent contacts are always resolved first.

#### Acceptance Criteria

1. WHEN an email is sent to a contact, THE Contact_Store SHALL increment that contact's Frequency_Score by 1 and update the last interaction timestamp to the current UTC time.
2. WHEN a contact is referenced in any command (email, calendar, Drive sharing), THE Contact_Store SHALL increment that contact's Frequency_Score by 1.
3. WHEN partial-name auto-suggestion is triggered, THE Contact_Resolver SHALL rank candidates by Frequency_Score descending as the primary sort key, with last interaction timestamp descending as the secondary sort key.
4. THE Contact_Resolver SHALL return auto-suggestions within 200 ms of receiving the partial name input for a contact database of up to 10,000 records.

---

### Requirement 8: Universal Entity Memory

**User Story:** As a BayBot user, I want BayBot to remember any entity I introduce — files, projects, applications, locations, websites, and courses — so that I can refer to them by natural name in future commands.

#### Acceptance Criteria

1. THE Entity_Store SHALL persist entity records with the fields: unique ID, entity type (one of: person, file, project, application, location, website, course, organisation), canonical name, list of aliases, canonical path or URL, confidence score (float 0.0–1.0), and last accessed timestamp.
2. WHEN the user introduces an entity using a command such as "Remember this as my [nickname]" or "Open [nickname]", THE EntityAgent SHALL create or update the Entity_Store record for that entity with the provided nickname as an alias.
3. WHEN BayBot encounters an unknown file path, application name, or URL in a user command, THE Entity_Resolver SHALL ask the user "What is [unknown value]?" and store the user's response as a new Entity record.
4. WHEN an entity is successfully resolved and an action is performed on it, THE Entity_Store SHALL increment that entity's confidence score by 0.1 (capped at 1.0) and update the last accessed timestamp.
5. WHEN the user resolves an entity via disambiguation, THE Entity_Store SHALL record the chosen entity and increase its confidence score by 0.1.

---

### Requirement 9: Contextual Pronoun and Reference Resolution

**User Story:** As a BayBot user, I want BayBot to understand pronouns and vague references like "her", "it", or "the file", so that I can issue follow-up commands naturally without repeating names.

#### Acceptance Criteria

1. WHILE a Session_Context contains a recently resolved person entity, WHEN the user refers to "her", "him", "them", or "they" in a subsequent command within the same session, THE Entity_Resolver SHALL resolve the pronoun to the most recently discussed person entity and use that entity's email address for the action.
2. WHILE a Session_Context contains a recently resolved file entity, WHEN the user refers to "it", "that file", or "the document" in a subsequent command within the same session, THE Entity_Resolver SHALL resolve the reference to the most recently discussed file entity.
3. WHEN a contextual reference is resolved, THE EntityAgent SHALL display the resolved entity name in the confirmation preview so the user can verify the resolution before the action proceeds.
4. IF the Session_Context contains no suitable recently discussed entity to resolve a pronoun against, THEN THE Entity_Resolver SHALL ask the user to clarify which person or file they mean rather than guessing.

---

### Requirement 10: Smart Entity Discovery for Files

**User Story:** As a BayBot user, I want BayBot to find files I ask about by searching common locations, so that I do not need to know the exact file path.

#### Acceptance Criteria

1. WHEN the user issues a command such as "Open my [file nickname]" and no Entity_Store record exists for that nickname, THE EntityAgent SHALL search Desktop, Downloads, Documents, Google Drive, and recently accessed files in that order, present the best match to the user for confirmation, and store the confirmed path as an Entity record.
2. WHEN a file search across local sources returns multiple candidates for the same nickname, THE EntityAgent SHALL present up to three candidates with their paths and let the user choose, then store the chosen result.
3. WHEN the user confirms a file path during discovery, THE EntityAgent SHALL store that association permanently so future references to the same nickname resolve directly without re-searching.
4. IF no matching file is found across all search locations, THEN THE EntityAgent SHALL inform the user that the file was not found and offer to search Google Drive instead.

---

### Requirement 11: Google Drive Semantic File Search

**User Story:** As a BayBot user, I want to find files in Google Drive using human-friendly descriptions instead of exact file names, so that I can access my files conversationally.

#### Acceptance Criteria

1. WHEN the user issues a command such as "Open my [description]" or "Find my [description]", THE Drive_Intelligence component SHALL search the Drive_Index using the description as a semantic query against file names, folder names, and indexed metadata, and return ranked results.
2. WHEN the Drive_Index does not contain a matching file for the description, THE Drive_Intelligence component SHALL fall back to querying the Google Drive API with the description as a full-text search query.
3. WHEN a Drive search returns multiple results, THE Drive_Intelligence component SHALL present up to five candidates sorted by relevance score descending, and ask the user to select one before performing any action.
4. WHEN the user selects a file from search results, THE EntityAgent SHALL store the file name, Drive file ID, and user-provided nickname as an Entity record for future direct resolution.
5. THE Drive_Intelligence component SHALL complete a Drive semantic search and return results within 3 seconds for an index of up to 10,000 files.

---

### Requirement 12: File Memory Nicknames

**User Story:** As a BayBot user, I want to give files memorable nicknames, so that I can refer to my resume, certificates, or reports by natural names in any command.

#### Acceptance Criteria

1. WHEN the user issues "Remember this as my [nickname]" immediately after opening or referencing a file, THE EntityAgent SHALL associate the current file's Drive ID and local path (if available) with the nickname and store it in the Entity_Store.
2. WHEN the user issues a command referencing a known nickname (e.g., "Send my resume to Vishnu Priya"), THE Entity_Resolver SHALL resolve the nickname to the stored Drive file ID or local path without requiring a search.
3. WHEN the user requests the "latest" version of a file (e.g., "Show latest resume"), THE Drive_Intelligence component SHALL query the Drive API for all files sharing the base name and return the one with the most recent `modifiedTime`.
4. WHEN a nickname resolves to a Drive file and the resolved file's `modifiedTime` is more than 30 days older than another file with the same base name, THE Drive_Intelligence component SHALL alert the user that a newer version may exist and offer to update the nickname.

---

### Requirement 13: AI-Powered File Summaries

**User Story:** As a BayBot user, I want BayBot to summarise or extract key points from my Drive documents, so that I can quickly understand document content without opening them.

#### Acceptance Criteria

1. WHEN the user issues a command such as "Summarise my [file nickname]" or "Give key points from my [file nickname]", THE Drive_Intelligence component SHALL retrieve the file content from Google Drive (plain text, Google Docs text export, or PDF text extraction), pass it to the LLM with a summarisation prompt, and return the summary.
2. WHEN a file larger than 50,000 characters is submitted for summarisation, THE Drive_Intelligence component SHALL truncate the content to the first 50,000 characters and notify the user that only the first portion was summarised.
3. IF the LLM is unavailable during a summarisation request, THEN THE Drive_Intelligence component SHALL return the first 500 characters of the file content as a raw excerpt and notify the user that the LLM was unavailable.
4. WHEN the user asks "What certificates do I have?" or "List all my resumes", THE Drive_Intelligence component SHALL query the Drive_Index for files matching the category keyword, list the matching file names with their last modified dates, and present the result without opening any files.

---

### Requirement 14: Natural Drive Sharing

**User Story:** As a BayBot user, I want to share Drive files with contacts using natural commands, so that I can collaborate without navigating the Drive UI.

#### Acceptance Criteria

1. WHEN the user issues "Share my [file nickname] with [contact name]", THE Drive_Intelligence component SHALL resolve the file nickname through the Entity_Resolver, resolve the contact name through the Contact_Resolver, grant viewer access to the resolved email address via the Drive API, and send an email notification to the contact containing the Drive share link — all after a single Confirmation_Gate approval showing file name, contact name, email address, and intended share permission level.
2. WHEN the user issues "Share [file nickname] with [contact name] as editor", THE Drive_Intelligence component SHALL grant editor access rather than viewer access.
3. IF either the file resolution or the contact resolution fails during a share command, THEN THE Drive_Intelligence component SHALL report which resolution failed and halt the action without making any Drive API calls.

---

### Requirement 15: Drive Auto-Organisation

**User Story:** As a BayBot user, I want BayBot to organise my Drive automatically, so that files end up in appropriate folders without manual dragging.

#### Acceptance Criteria

1. WHEN the user issues "Organise my Drive", THE Drive_Intelligence component SHALL analyse the Drive_Index, group files into suggested destination folders based on file name keywords and MIME types, generate a preview listing of all proposed moves (source name → destination folder), and present the preview through the Confirmation_Gate before executing any moves.
2. WHEN the user confirms the auto-organisation through the Confirmation_Gate, THE Drive_Intelligence component SHALL execute all proposed moves via the Drive API and report the number of files moved.
3. WHEN the user rejects the auto-organisation preview, THE Drive_Intelligence component SHALL discard the proposed moves without modifying any files.
4. WHEN the Drive auto-organisation step detects files with identical names in different folders, THE Drive_Intelligence component SHALL include those pairs in the preview as potential duplicate candidates and ask the user to decide which copy to keep before moving.

---

### Requirement 16: Universal File Search

**User Story:** As a BayBot user, I want a single search command to look across Google Drive, Desktop, Downloads, Documents, and OneDrive simultaneously, so that I always find a file regardless of where it is stored.

#### Acceptance Criteria

1. WHEN the user issues a Universal_Search command (e.g., "Find [file description] everywhere"), THE Drive_Intelligence component SHALL query Google Drive, the local Desktop, Downloads, and Documents folders, and OneDrive (if configured) in parallel, collect all results, and return a unified ranked list within 5 seconds.
2. THE Universal_Search result list SHALL display, for each result: file name, source location (Drive / Desktop / Downloads / Documents / OneDrive), last modified date, and a relevance indicator.
3. WHEN a Universal_Search returns results from multiple sources containing files with the same name, THE Drive_Intelligence component SHALL group those results together and indicate that duplicates exist across sources.

---

### Requirement 17: Email and Drive Integration

**User Story:** As a BayBot user, I want to send a Drive file to a contact in a single natural command, so that sharing files over email requires no manual file hunting.

#### Acceptance Criteria

1. WHEN the user issues "Send my [file nickname] to [contact name]", THE EmailAgent SHALL resolve the file nickname through the Entity_Resolver, resolve the contact name through the Contact_Resolver, generate an email body using the LLM referencing the file, include the Drive share link, and present the complete preview (recipient name, email, subject, body, file name and link) through the Confirmation_Gate before sending.
2. WHEN the user issues "Send my latest [base name] to [contact name]", THE Drive_Intelligence component SHALL identify the most recently modified file matching the base name, use its Drive link in the email, and proceed with the standard send preview and Confirmation_Gate flow.
3. IF the file resolution step fails during an email-plus-Drive command, THEN THE EmailAgent SHALL report the failure and halt without sending any email or modifying any Drive permissions.

---

### Requirement 18: Natural Language Calendar Scheduling

**User Story:** As a BayBot user, I want to schedule events using natural language that includes attendee names, so that I do not need to type email addresses when creating calendar invites.

#### Acceptance Criteria

1. WHEN the user issues "Schedule [event title] with [contact name] [date expression] at [time expression]", THE Calendar_Intelligence component SHALL resolve the contact name through the Contact_Resolver, parse the date and time using the existing `_resolve_date_string` helper, create a calendar event with the resolved email address as an attendee, and present the full event preview (title, date/time, attendee name, attendee email) through the Confirmation_Gate before creating the event.
2. WHEN a scheduling command omits a time, THE Calendar_Intelligence component SHALL check the user's calendar for available slots on the specified date, suggest up to three free 1-hour slots, and ask the user to choose one before proceeding.
3. WHEN a scheduling command omits a date, THE Calendar_Intelligence component SHALL ask the user "When should I schedule this?" before proceeding.
4. WHEN a scheduling command contains an attendee name that is ambiguous in the Contact_Store, THE Calendar_Intelligence component SHALL invoke the Contact_Resolver disambiguation flow before creating any event.
5. WHEN the user confirms event creation through the Confirmation_Gate, THE Calendar_Intelligence component SHALL increment the Frequency_Score of all resolved attendee contacts by 1 in the Contact_Store.

---

### Requirement 19: Smart Availability and Free Slot Detection

**User Story:** As a BayBot user, I want BayBot to find free time in my calendar automatically, so that I can schedule meetings and study blocks without manually scanning my schedule.

#### Acceptance Criteria

1. WHEN the user issues "When am I free tomorrow?" or "Find a [N]-hour slot [date expression]", THE Calendar_Intelligence component SHALL query the CalendarService for all events on the specified date, compute free intervals between 08:00 and 22:00 (local time) that are at least N hours long, and return up to three free slots as human-readable time ranges.
2. WHEN the user issues "Find a time when [name1] and [name2] are free [date expression]", THE Calendar_Intelligence component SHALL resolve both names through the Contact_Resolver, query each attendee's free/busy information via the Google Calendar freebusy API, compute the intersection of free intervals, and return common free slots.
3. IF no free slot of the requested duration is found on the specified date, THEN THE Calendar_Intelligence component SHALL inform the user that no matching slot was found and suggest the nearest available date that has a qualifying slot.

---

### Requirement 20: Conflict Detection

**User Story:** As a BayBot user, I want BayBot to warn me before scheduling events that overlap with existing commitments, so that I never accidentally double-book myself.

#### Acceptance Criteria

1. WHEN a new event is proposed for a time window that overlaps with an existing event in the user's calendar, THE Calendar_Intelligence component SHALL display a conflict warning showing the existing event's title and time, and present available alternative slots before asking for confirmation.
2. WHEN the user acknowledges a conflict and selects an alternative slot, THE Calendar_Intelligence component SHALL use the chosen slot for the new event and proceed through the standard Confirmation_Gate flow.
3. WHEN the user explicitly overrides a detected conflict and insists on the original time, THE Calendar_Intelligence component SHALL proceed to the Confirmation_Gate with the original time and include a note in the event description stating that a conflict was overridden.

---

### Requirement 21: Conversational Event Rescheduling

**User Story:** As a BayBot user, I want to move or adjust events using natural language, so that I can manage schedule changes conversationally.

#### Acceptance Criteria

1. WHEN the user issues "Move [event name] to [new date/time expression]", THE Calendar_Intelligence component SHALL search the user's upcoming events for the best title match, present the matched event (title, current time, new proposed time) through the Confirmation_Gate, and update the event's start and end times upon confirmation.
2. WHEN the user issues "Push all [time descriptor] events to tomorrow" (e.g., "all evening events"), THE Calendar_Intelligence component SHALL identify all events on today's calendar matching the time descriptor, present the complete list of proposed moves through the Confirmation_Gate as a single batched action, and apply all moves upon a single confirmation.
3. IF the event name supplied in a rescheduling command matches no event in the upcoming 30 days, THEN THE Calendar_Intelligence component SHALL inform the user that no matching event was found and ask the user to confirm the event name.

---

### Requirement 22: Reminder System

**User Story:** As a BayBot user, I want to set one-time and recurring reminders using natural language, so that I never miss important tasks or deadlines.

#### Acceptance Criteria

1. WHEN the user issues a one-time reminder command (e.g., "Remind me about [topic] on [date] at [time]"), THE Calendar_Intelligence component SHALL create a Google Calendar reminder event with a 10-minute popup notification and confirm the creation with the topic, date, and time displayed.
2. WHEN the user issues a recurring reminder command (e.g., "Gym every day at 6 AM" or "AWS study every Saturday at 8 PM"), THE Calendar_Intelligence component SHALL create a recurring Google Calendar event with the appropriate Recurrence_Rule, display the pattern and start date through the Confirmation_Gate, and create the event upon confirmation.
3. WHEN the user issues a recurring event creation command, THE Calendar_Intelligence component SHALL validate the Recurrence_Rule before presenting the Confirmation_Gate; IF the rule is invalid, THEN THE Calendar_Intelligence component SHALL return a descriptive error and request a corrected recurrence expression.

---

### Requirement 23: Goal-Based Schedule Blocking

**User Story:** As a BayBot user, I want to block time for personal goals automatically, so that I achieve consistent study, exercise, or project work without manually finding free slots.

#### Acceptance Criteria

1. WHEN the user issues "I want to [goal] for [N] hours this week", THE Calendar_Intelligence component SHALL compute the total free time available in the current week (Monday–Sunday), divide the N hours into sessions of up to 2 hours each, schedule the sessions in the earliest available free slots between 08:00 and 22:00, and present the full proposed schedule through the Confirmation_Gate before creating any events.
2. WHEN the user confirms the goal schedule through the Confirmation_Gate, THE Calendar_Intelligence component SHALL create all proposed calendar events using the Recurrence_Rule `FREQ=WEEKLY` if the goal is recurring, or as individual events for a one-week goal.
3. IF fewer free slots exist this week than are needed to fulfil the full N hours, THEN THE Calendar_Intelligence component SHALL inform the user of the shortfall, show how many hours can be scheduled, and ask whether to schedule what is available or look into the following week.

---

### Requirement 24: Calendar and Drive Integration

**User Story:** As a BayBot user, I want to attach Drive documents to calendar events in a single command, so that meeting participants always have the relevant materials.

#### Acceptance Criteria

1. WHEN the user issues "Schedule [event title] and attach [file nickname]", THE Calendar_Intelligence component SHALL resolve the file nickname through the Entity_Resolver, obtain the Drive share link, include the link in the event description, and present the full preview (title, date/time, attendees, attached file name and link) through the Confirmation_Gate before creating the event.
2. IF the file resolution fails during an event-plus-Drive command, THEN THE Calendar_Intelligence component SHALL report the failure and allow the user to either proceed without the attachment or cancel the scheduling.

---

### Requirement 25: Calendar and Email Integration

**User Story:** As a BayBot user, I want BayBot to automatically generate and send calendar invites by email, so that attendees receive proper invitations without manual compose steps.

#### Acceptance Criteria

1. WHEN a new calendar event with at least one attendee is confirmed through the Confirmation_Gate, THE Calendar_Intelligence component SHALL generate an invite email (subject: "Invitation: [event title]", body including date/time/location) and send it to each attendee's resolved email address via the EmailAgent.
2. WHEN the user issues "Send a calendar invite for [event name] to [contact name]", THE Calendar_Intelligence component SHALL resolve the contact through the Contact_Resolver, retrieve the matching upcoming event, generate the invite email, and present the email preview through the Confirmation_Gate before sending.

---

### Requirement 26: Daily Briefing

**User Story:** As a BayBot user, I want a structured daily briefing that covers all my commitments and free time, so that I can plan my day instantly.

#### Acceptance Criteria

1. WHEN the user issues "What's my day like?" or triggers the morning briefing, THE Calendar_Intelligence component SHALL retrieve today's events from the CalendarService, identify all task deadlines and reminders for the day, compute free slots between 08:00 and 22:00, and return a Daily_Briefing that includes: a list of scheduled events with times, a list of due tasks and reminders, a list of free time slots, and a summary sentence.
2. THE Daily_Briefing SHALL be generated and returned within 5 seconds of the user's request.
3. WHEN no events exist for the day, THE Calendar_Intelligence component SHALL include a note in the Daily_Briefing that the calendar is clear and list available free slots.

---

### Requirement 27: Follow-Up Scheduling

**User Story:** As a BayBot user, I want BayBot to remember meeting context and offer to schedule follow-ups, so that I never lose track of action items from meetings.

#### Acceptance Criteria

1. WHEN the user issues "Schedule a follow-up [time expression]" after a meeting has occurred or is in the Session_Context, THE Calendar_Intelligence component SHALL retrieve the most recently completed or referenced event from the Session_Context, pre-populate the follow-up event's title as "Follow-up: [original title]", copy the original attendees list, and present the follow-up event preview through the Confirmation_Gate.
2. WHEN the user confirms the follow-up event, THE Calendar_Intelligence component SHALL create the event with the pre-populated title and attendees, and send invite emails via the EmailAgent to all attendees.
3. IF no prior meeting exists in the Session_Context, THEN THE Calendar_Intelligence component SHALL ask the user "Which meeting should I follow up on?" before proceeding.

---

### Requirement 28: Executive Assistant Mode

**User Story:** As a BayBot user, I want BayBot to analyse my entire week's commitments and propose an optimised schedule, so that I can proactively manage my time like an executive assistant would.

#### Acceptance Criteria

1. WHEN the user issues "Manage my week", THE Calendar_Intelligence component SHALL retrieve all events, reminders, and goal-blocks for the current Monday–Sunday period, analyse for conflicts and under-utilised free slots, and produce a proposed optimised weekly schedule that includes: resolved conflicts with alternative slots, suggested goal-blocks for unused free time, and any proposed event consolidations.
2. WHEN THE Calendar_Intelligence component produces a weekly optimised schedule, it SHALL present the complete set of proposed changes through a single Confirmation_Gate preview listing every proposed modification before making any calendar API calls.
3. WHEN the user confirms the optimised schedule through the Confirmation_Gate, THE Calendar_Intelligence component SHALL apply all proposed changes via the CalendarService and report the total number of events created, moved, or removed.
4. IF the Calendar_Intelligence component identifies more than 20 proposed changes in a single executive assistant run, THEN THE Calendar_Intelligence component SHALL group the changes into categories (conflicts resolved, goal blocks added, consolidations) and present category summaries with counts before the Confirmation_Gate, allowing the user to approve or skip each category independently.

---

### Requirement 29: NLP Intent Extension

**User Story:** As a BayBot developer, I want all new contact, entity, Drive, and calendar commands to be recognised as structured intents by the CommandParser, so that the existing NLP pipeline handles the new capabilities without requiring hardcoded keyword detection only.

#### Acceptance Criteria

1. THE CommandParser SHALL be extended with the following new intent types: `ResolveContact`, `CreateContact`, `UpdateContact`, `ResolveEntity`, `CreateEntity`, `DriveSemanticSearch`, `DriveShare`, `DriveOrganise`, `DriveSummarise`, `UniversalSearch`, `SmartSchedule`, `FindFreeSlot`, `RescheduleEvent`, `SetReminder`, `SetRecurringEvent`, `GoalBlock`, `DailyBriefing`, `FollowUpSchedule`, `ExecutiveAssistant`.
2. WHEN the CommandParser parses a contact-related instruction, THE CommandParser SHALL populate a `ResolveContact` or `CreateContact` intent with fields: `contact_name`, `email`, `alias`, and `raw_instruction`.
3. WHEN the CommandParser parses a Drive-related instruction, THE CommandParser SHALL populate the appropriate Drive intent with fields: `file_nickname`, `contact_name`, `action`, and `raw_instruction`.
4. WHEN the CommandParser parses a calendar-related instruction with an attendee name, THE CommandParser SHALL populate the `SmartSchedule` intent with fields: `title`, `attendees` (list of names), `start_time`, `end_time`, `file_nickname`, and `raw_instruction`.
5. WHEN the LLM is unavailable, THE CommandParser SHALL fall back to regex heuristics for all new intent types and return a best-effort populated intent rather than `UnknownIntent`.

---

### Requirement 30: Agent Registration and Routing

**User Story:** As a BayBot developer, I want all new agents to be registered in the AgentRegistry and routed correctly by the Orchestrator, so that new capabilities are reachable through the existing request-handling pipeline.

#### Acceptance Criteria

1. THE ContactAgent SHALL be registered in the `AgentRegistry` within `build_orchestrator` with the capability keywords: "contact", "who is", "remember email", "add contact", "update contact", "alias".
2. THE EntityAgent SHALL be registered in the `AgentRegistry` within `build_orchestrator` with the capability keywords: "entity", "open my", "remember this as", "resolve", "what is".
3. WHEN the Orchestrator's `route` method scores capability keywords, THE ContactAgent and EntityAgent SHALL each receive at least one-point scoring boost for any instruction that contains their primary keywords.
4. WHEN a ContactAgent or EntityAgent action is irreversible (create, update, delete), THE agent SHALL set a `HighRiskAction` on the returned `AgentResult` and route through the Confirmation_Gate before committing to the store.
5. THE `build_orchestrator` function SHALL construct and register the ContactAgent and EntityAgent with references to the Contact_Store and Entity_Store respectively, using the same `BaybotPaths` pattern used for the existing `SQLiteMemoryStore`.

---

### Requirement 31: Data Durability and Privacy

**User Story:** As a BayBot user, I want all contact and entity data to be stored locally and to respect privacy mode, so that my personal information never leaves my device without my consent.

#### Acceptance Criteria

1. THE Contact_Store and Entity_Store SHALL store all data in SQLite files within the `BaybotPaths.db` directory, and SHALL NOT transmit any contact or entity data to external services.
2. WHILE privacy mode is enabled in `BaybotConfig.privacy.mode`, THE ContactAgent and EntityAgent SHALL refuse to create or update any records and SHALL inform the user that privacy mode prevents data storage.
3. THE Contact_Store and Entity_Store SHALL support export to JSON and import from JSON using the same pattern as `SQLiteMemoryStore.export_json` and `SQLiteMemoryStore.import_json`, allowing the user to back up and restore contact and entity data.
4. WHEN the user issues "Export contacts" or "Export entities", THE ContactAgent or EntityAgent SHALL write a JSON export file to `BaybotPaths.db / "contacts_export.json"` or `"entities_export.json"` respectively, and confirm the export with the file count and path.
```
