"""
What Aletta says when a movement is refused or ends early.

ROS-free. The skill server and the approach node explain themselves for the log
("autonomy stopped (/approach_safety_monitor): floor 0.35 m ahead gives no
depth"). Read aloud, that helps nobody: here it becomes one plain sentence and,
where there is one, what the operator can do. A message nobody foresaw gets a
general sentence; the original is always in the log.

No end of a sentence may be a movement command by itself: the microphone may
catch it (test_voice_actions checks this against the command parser).
"""

import re


def _side(degrees):
    """Return where `degrees` (counter-clockwise from straight ahead) is: (English, Polish)."""
    degrees = float(degrees) % 360.0
    if degrees <= 45.0 or degrees >= 315.0:
        return 'in front of me', 'przede mną'
    if degrees < 135.0:
        return 'on my left side', 'po mojej lewej stronie'
    if degrees <= 225.0:
        return 'behind me', 'za mną'
    return 'on my right side', 'po mojej prawej stronie'


def _close(match):
    english, polish = _side(match.group(1))
    return ('Something is too close {}.'.format(english),
            'Coś jest za blisko {}.'.format(polish))


def _blind(match):
    where = match.group(1)
    where = {'to the left': 90, 'behind': 180, 'to the right': 270}.get(where, where)
    english, polish = _side(where)
    return ('My lidar cannot see what is {}, so I will not go there.'.format(english),
            'Mój lidar nie widzi, co jest {}, więc tam nie pójdę.'.format(polish))


def _not_found(match):
    # Not "I could not find ...": "find the chair" is a command.
    return ('I do not see {} anywhere.'.format(match.group(1)),
            'Nie udało mi się znaleźć: {}.'.format(match.group(1)))


def _too_far(match):
    return ('That is too far. I can walk at most {:g} meters at a time.'.format(
                float(match.group(1))),
            'To za daleko. Jednorazowo mogę przejść najwyżej {} m.'.format(
                ('%g' % float(match.group(1))).replace('.', ',')))


OBSTACLE = ('Something is in the way in front of me.', 'Coś stoi mi na drodze.')
NO_MOTION = ('I tried, but I am not moving. Please check the robot.',
             'Próbuję, ale się nie ruszam. Proszę sprawdzić robota.')
NOT_RUNNING = ('A part of my movement software is not running.',
               'Część mojego oprogramowania ruchu nie działa.')

# First match wins. (pattern, (English, Polish) or a function of the match that returns them)
REASONS = [(re.compile(pattern), say) for pattern, say in (
    # These list possible causes ("not armed, ..."), so they come before the causes themselves.
    (r'robot (did not move|did not turn in .* follow the command|not turning|not walking'
     r'|not moving)|does not follow the command', NO_MOTION),
    (r'emergency stop is latched|ESTOP latched|e-stop is latched',
     ('The emergency stop is on. Please reset it first.',
      'Wyłącznik awaryjny jest aktywny. Najpierw trzeba go zresetować.')),
    (r'Autonomous Mode is off',
     ('Autonomous Mode is off. Please switch it on in the cockpit.',
      'Tryb autonomiczny jest wyłączony. Proszę włączyć go w kokpicie.')),
    (r'(?:robot|motion) is not armed',
     ('I am not armed. Please arm me in the cockpit first.',
      'Nie jestem uzbrojona. Proszę najpierw uzbroić mnie w kokpicie.')),
    (r'robot is walking; gestures',
     ('I can only do that while I stand still.', 'Mogę to zrobić tylko, gdy stoję w miejscu.')),
    (r'gesture is still playing|gesture is in flight|holding a gesture|another gesture was sent',
     ('My arms are still busy. Please ask again in a moment.',
      'Moje ręce są jeszcze zajęte. Proszę zapytać za chwilę.')),
    (r'does not allow gestures|gestures only while upright|robot leans',
     ('I can only do that while I stand upright in walking mode.',
      'Mogę to zrobić tylko, gdy stoję prosto w trybie chodzenia.')),
    (r'does not know that gesture|arm SDK topic|the gesture did not end|gesture service',
     ('My arms do not answer as they should.', 'Moje ręce nie reagują tak, jak powinny.')),
    (r'battery is at|no battery reading',
     ('My battery is too low, or I cannot read it.',
      'Mam za słabą baterię albo nie mogę jej odczytać.')),
    (r'free .*needed all round',
     ('I need more room around me before I can start.',
      'Potrzebuję więcej miejsca wokół siebie, żeby zacząć.')),
    (r'free ahead: .* needed',
     ('I need more free floor in front of me.',
      'Potrzebuję więcej wolnej podłogi przed sobą.')),
    (r'camera does not see the way|sends no pictures|first lidar and camera readings',
     ('My cameras or my lidar do not show me enough yet.',
      'Moje kamery albo lidar jeszcze nie pokazują mi wystarczająco dużo.')),
    (r'is still running', ('I am still busy with something else.',
                           'Jestem jeszcze zajęta czymś innym.')),
    (r'time limit of', ('It took too long.', 'Trwało to za długo.')),
    (r'arms were not lowered',
     ('My arms do not answer as they should.', 'Moje ręce nie reagują tak, jak powinny.')),
    (r'allow_motion',
     ('Movement is disabled on this robot.', 'Ruch jest na tym robocie wyłączony.')),
    (r'operator heartbeat lost',
     ('I lost the connection to the operator.', 'Straciłam połączenie z operatorem.')),
    (r'bridge not healthy|robot is not ready',
     ('I get no data from my body, so I will not move.',
      'Nie mam danych z mojego ciała, więc się nie ruszę.')),
    (r'too dark', ('It is too dark for my camera. Please switch on a light.',
                   'Jest za ciemno dla mojej kamery. Proszę włączyć światło.')),
    (r'floor ends',
     ('The floor seems to end in front of me.', 'Podłoga przede mną chyba się kończy.')),
    (r'floor ahead not visible',
     ('My camera is covered, or something is right in front of it.',
      'Moja kamera jest zasłonięta albo coś jest tuż przed nią.')),
    (r'no fresh free-space data|no camera frames|obstacle monitor \S+ silent|no obstacle monitor',
     ('My camera check is not working, so I will not move.',
      'Kontrola z kamery nie działa, więc się nie ruszę.')),
    (r'safe distance violation|something low|no way round|obstacle check not ok'
     r'|something is too close',
     OBSTACLE),
    (r'lidar sees nothing toward (\d+) deg', _blind),
    (r'lidar cannot see (to the left|to the right|behind)', _blind),
    (r'(?:obstacle|something) .* toward (\d+) deg', _close),
    (r'no lidar',
     ('My lidar is not working, so I will not move.',
      'Mój lidar nie działa, więc się nie ruszę.')),
    (r'no fresh odometry|no TF ',
     ('I do not know my position, so I will not move.',
      'Nie znam swojej pozycji, więc się nie ruszę.')),
    (r'drifted',
     ('I was drifting off course, so I stopped.',
      'Znosiło mnie z kursu, więc ruch został przerwany.')),
    (r'over the ([\d.]+) m limit', _too_far),
    (r'step limit', ('Those are too many steps at once. I can do five.',
                     'To za dużo kroków naraz. Mogę wykonać pięć.')),
    (r'degree limit', ('That turn is too large for me.', 'Ten obrót jest dla mnie za duży.')),
    (r'too short|too small',
     ('That movement is too small for me.', 'Ten ruch jest dla mnie za mały.')),
    (r'cannot look for (.+?):', lambda m: (
        'I do not know how to recognize {}.'.format(m.group(1)),
        'Nie umiem rozpoznać: {}.'.format(m.group(1)))),
    (r'^(.+?) not found', _not_found),
    (r'turned only', ('I could not finish the turn.', 'Nie udało mi się dokończyć obrotu.')),
    (r'did not reach|rejected the goal|not reached|timeout after',
     ('I could not get there.', 'Nie udało mi się tam dotrzeć.')),
    (r'VLM query failed',
     ('I get no answer from my camera check.', 'Nie mam odpowiedzi z kontroli kamery.')),
    (r'not running|not available|did not start|refused the goal', NOT_RUNNING),
)]
UNKNOWN = ('I cannot do that now. The reason is in the log.',
           'Nie mogę tego teraz zrobić. Powód jest w logu.')


def refusal_phrase(message, language):
    """Return the plain sentence for a skill's or an approach's failure `message`."""
    message = str(message or '')
    english = language == 'en'
    before = ''
    step = re.match(r'step (\d+) of \d+: ', message)      # of a combined command
    if step:
        message = message[step.end():]
        before = ('Step {} did not work. ' if english
                  else 'Krok {} się nie udał. ').format(step.group(1))
    stopped = re.match(r'stopped after ([\d.]+) of [\d.]+ m', message)
    if stopped and float(stopped.group(1)) >= 0.1:
        dist = stopped.group(1)
        before += ('I stopped after {} meters. '.format(dist) if english
                   else 'Zatrzymałam się po {} m. '.format(dist.replace('.', ',')))
    for pattern, say in REASONS:
        match = pattern.search(message)
        if match:
            phrases = say(match) if callable(say) else say
            break
    else:
        phrases = UNKNOWN
    after = ''
    if 'the other way is free' in message:
        after = (' I still have room on the other side.' if english
                 else ' Po drugiej stronie mam jeszcze miejsce.')
    elif 'step back first' in message:
        after = (' I need more room before I can do that.' if english
                 else ' Potrzebuję najpierw więcej miejsca.')
    return before + phrases[0 if english else 1] + after
