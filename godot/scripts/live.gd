class_name Live
extends Node
## A live session from `fraktal sim-serve` (FRK-184, FRK-197): connects over a WebSocket, keeps the
## last two snapshots to interpolate between, and sends the player's car as the avatar. The wire
## format is in src/fraktal/simserve.py: one JSON `hello`, then a binary frame per tick ("FSN1",
## tick, car count, person count, and float32 arrays x, y, heading, speed for cars, then people).
## Replies to commands are JSON text: {"ack": ...} or {"error": ...}.

const MAGIC := "FSN1"
const HEADER := 16
const FIELDS := ["x", "y", "heading", "speed"]

var peer := WebSocketPeer.new()
var hello := {}
var prev := {}
var cur := {}
var frames := 0
var acks := 0
var errors: Array[String] = []
var step_s := 0.1
var _cur_at := 0.0
var _closed := false


func open(url: String) -> Error:
	return peer.connect_to_url(url)


## Reads whatever has arrived. Call it every frame.
func poll() -> void:
	peer.poll()
	var state := peer.get_ready_state()
	if state == WebSocketPeer.STATE_CLOSED:
		_closed = true
	if state != WebSocketPeer.STATE_OPEN:
		return
	while peer.get_available_packet_count() > 0:
		var packet := peer.get_packet()
		if peer.was_string_packet():
			_text(packet.get_string_from_utf8())
		else:
			_frame(packet)


func is_open() -> bool:
	return peer.get_ready_state() == WebSocketPeer.STATE_OPEN


func is_closed() -> bool:
	return _closed


func ready_to_draw() -> bool:
	return not cur.is_empty()


## How far through the step from `prev` to `cur` we are: the picture runs one tick behind the server.
func alpha() -> float:
	return clampf((Time.get_ticks_msec() / 1000.0 - _cur_at) / step_s, 0.0, 1.0)


func tick() -> int:
	return int(cur.get("tick", -1))


## The player's car: tile metres, radians, m/s (the server takes 0 to 100).
func send_avatar(x: float, y: float, heading: float, speed: float) -> void:
	if is_open():
		peer.send_text(JSON.stringify({"kind": "avatar", "x": x, "y": y, "heading": heading, "speed": clampf(speed, 0.0, 99.0)}))


## Tells a hosted session's gateway the viewer is still there (it ends sessions that go quiet).
func ping() -> void:
	if is_open():
		peer.send_text('{"kind": "ping"}')


func send_avatar_off() -> void:
	if is_open():
		peer.send_text(JSON.stringify({"kind": "avatar_off"}))


func _text(text: String) -> void:
	var parsed = JSON.parse_string(text)
	if typeof(parsed) != TYPE_DICTIONARY:
		errors.append("not JSON: " + text.left(80))
	elif parsed.has("hello"):
		hello = parsed["hello"]
		step_s = float(hello.get("dt", 0.1))
	elif parsed.has("ack"):
		acks += 1
	elif parsed.has("pong") or parsed.has("status") or parsed.has("closing"):
		pass
	elif parsed.has("refused"):
		errors.append("refused: " + str(parsed["refused"]))
	elif parsed.has("error"):
		errors.append(str(parsed["error"]))


func _frame(packet: PackedByteArray) -> void:
	var f := decode(packet)
	if f.is_empty():
		errors.append("bad frame of %d bytes" % packet.size())
		return
	prev = cur if not cur.is_empty() else f
	cur = f
	_cur_at = Time.get_ticks_msec() / 1000.0
	frames += 1


## A frame as {"tick", "cars": {x, y, heading, speed}, "people": {...}}, or {} if it is not one.
static func decode(packet: PackedByteArray) -> Dictionary:
	if packet.size() < HEADER or packet.slice(0, 4).get_string_from_ascii() != MAGIC:
		return {}
	var n_cars := packet.decode_u32(8)
	var n_people := packet.decode_u32(12)
	if packet.size() != HEADER + 16 * (n_cars + n_people):
		return {}
	var out := {"tick": packet.decode_u32(4)}
	var at := HEADER
	for pair in [["cars", n_cars], ["people", n_people]]:
		var group := {}
		for field in FIELDS:
			group[field] = packet.slice(at, at + 4 * pair[1]).to_float32_array()
			at += 4 * pair[1]
		out[pair[0]] = group
	return out
