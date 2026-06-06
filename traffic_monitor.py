from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, CONFIG_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib import hub
import numpy as np
import os
import joblib
import time
from collections import defaultdict

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow.keras.models import load_model


class AITrafficMonitor(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(AITrafficMonitor, self).__init__(*args, **kwargs)

        self.datapaths    = {}
        self.prev_stats   = {}
        self.traffic_buffer  = defaultdict(list)
        self.blocked_ports   = {}          # port -> timestamp
        self.alert_counts    = defaultdict(int)
        self.consecutive_clean = defaultdict(int)

        # ── Tuning knobs ──────────────────────────────────────────
        self.poll_interval   = 1       # seconds between stat polls
        self.time_steps      = 5       # LSTM sequence length
        self.vol_threshold   = 5000    # pkts per interval → hard block
        self.ai_threshold    = 0.03    # LSTM confidence → soft block
        self.unblock_after   = 60      # seconds before auto-unblock review
        self.clean_needed    = 3       # consecutive clean polls to unblock
        # ──────────────────────────────────────────────────────────

        self.logger.info("=" * 60)
        self.logger.info("  Loading AI model and scaler...")
        self.model  = load_model('ddos_lstm_clean.keras')
        self.scaler = joblib.load('scaler.save')
        self.logger.info("  ✅  AI Defense System Online!")
        self.logger.info(f"  Poll interval : {self.poll_interval}s")
        self.logger.info(f"  Vol threshold : {self.vol_threshold:,} pkts/interval")
        self.logger.info(f"  AI threshold  : {self.ai_threshold:.0%}")
        self.logger.info("=" * 60)

        self.monitor_thread = hub.spawn(self._monitor)

    # ──────────────────────────────────────────────────────────────
    #  OpenFlow handshake
    # ──────────────────────────────────────────────────────────────

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        datapath = ev.msg.datapath
        ofproto  = datapath.ofproto
        parser   = datapath.ofproto_parser
        match    = parser.OFPMatch()
        actions  = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                           ofproto.OFPCML_NO_BUFFER)]
        self._add_flow(datapath, priority=0, match=match, actions=actions)
        self.logger.info(f"✅  Switch {datapath.id} connected.")

    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, CONFIG_DISPATCHER])
    def _state_change_handler(self, ev):
        datapath = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            self.datapaths[datapath.id] = datapath
            self.logger.info(f"📡  Datapath {datapath.id} registered.")
        elif ev.state == CONFIG_DISPATCHER:
            self.datapaths.pop(datapath.id, None)
            self.logger.warning(f"📡  Datapath {datapath.id} disconnected.")

    # ──────────────────────────────────────────────────────────────
    #  Flow helpers
    # ──────────────────────────────────────────────────────────────

    def _add_flow(self, datapath, priority, match, actions,
                  idle_timeout=0, hard_timeout=0, buffer_id=None):
        ofproto = datapath.ofproto
        parser  = datapath.ofproto_parser
        inst    = [parser.OFPInstructionActions(
                       ofproto.OFPIT_APPLY_ACTIONS, actions)]
        kwargs  = dict(datapath=datapath, priority=priority,
                       match=match, instructions=inst,
                       idle_timeout=idle_timeout,
                       hard_timeout=hard_timeout)
        if buffer_id:
            kwargs['buffer_id'] = buffer_id
        datapath.send_msg(parser.OFPFlowMod(**kwargs))

    def _install_drop(self, datapath, port_no):
        parser = datapath.ofproto_parser
        match  = parser.OFPMatch(in_port=port_no)
        self._add_flow(datapath, priority=200,
                       match=match, actions=[],
                       idle_timeout=0, hard_timeout=0)
        self.logger.error(
            f"🛡️  DROP flow-mod installed — "
            f"Port {port_no} on datapath {datapath.id}")

    def _remove_drop(self, datapath, port_no):
        ofproto = datapath.ofproto
        parser  = datapath.ofproto_parser
        match   = parser.OFPMatch(in_port=port_no)
        mod = parser.OFPFlowMod(
            datapath=datapath,
            command=ofproto.OFPFC_DELETE,
            out_port=ofproto.OFPP_ANY,
            out_group=ofproto.OFPG_ANY,
            priority=200,
            match=match
        )
        datapath.send_msg(mod)
        self.logger.info(
            f"🔓  DROP rule removed — Port {port_no} unblocked.")

    # ──────────────────────────────────────────────────────────────
    #  Polling loop  (now every 1 second)
    # ──────────────────────────────────────────────────────────────

    def _monitor(self):
        while True:
            for dp in list(self.datapaths.values()):
                self._request_stats(dp)
            hub.sleep(self.poll_interval)   # ← was 5, now 1

    def _request_stats(self, datapath):
        ofproto = datapath.ofproto
        parser  = datapath.ofproto_parser
        req = parser.OFPPortStatsRequest(datapath, 0, ofproto.OFPP_ANY)
        datapath.send_msg(req)

    # ──────────────────────────────────────────────────────────────
    #  Stats reply → detection
    # ──────────────────────────────────────────────────────────────

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def _port_stats_reply_handler(self, ev):
        datapath = ev.msg.datapath
        body     = ev.msg.body

        for stat in sorted(body, key=lambda s: s.port_no):
            port = stat.port_no
            if port == 0xFFFFFFFE:          # skip OVS LOCAL port
                continue

            # ── Delta calculation ──────────────────────────────────
            prev = self.prev_stats.get(port, (0, 0, 0, 0))
            # stored as (rx_pkts, tx_pkts, rx_bytes, tx_bytes)
            raw_bwd_pkts  = max(stat.rx_packets - prev[0], 0)
            raw_fwd_pkts  = max(stat.tx_packets - prev[1], 0)
            raw_bwd_bytes = max(stat.rx_bytes   - prev[2], 0)
            raw_fwd_bytes = max(stat.tx_bytes   - prev[3], 0)

            self.prev_stats[port] = (
                stat.rx_packets, stat.tx_packets,
                stat.rx_bytes,   stat.tx_bytes
            )

            total_pkts = raw_fwd_pkts + raw_bwd_pkts

            if total_pkts > 1000:
                self.logger.info(
                    f"📈  SPIKE Port {port} | "
                    f"FWD {raw_fwd_pkts:,}  BWD {raw_bwd_pkts:,} pkts"
                )

            # ── Already blocked? ───────────────────────────────────
            if port in self.blocked_ports:
                elapsed = int(time.time() - self.blocked_ports[port])

                if elapsed > self.unblock_after:
                    if total_pkts < 500:
                        self.consecutive_clean[port] += 1
                        if self.consecutive_clean[port] >= self.clean_needed:
                            self._remove_drop(datapath, port)
                            del self.blocked_ports[port]
                            self.consecutive_clean[port] = 0
                            self.alert_counts[port] = 0
                        else:
                            self.logger.info(
                                f"🔓  Port {port} quieting down — "
                                f"{self.consecutive_clean[port]}"
                                f"/{self.clean_needed} clean reads")
                    else:
                        # Still under attack — extend block
                        self.consecutive_clean[port] = 0
                        self.blocked_ports[port] = time.time()
                        self.logger.warning(
                            f"🔒  Port {port} still busy — "
                            f"block timer reset.")
                else:
                    self.logger.warning(
                        f"🔒  Port {port} blocked "
                        f"({elapsed}s / {self.unblock_after}s)")
                continue     # never run detection on a blocked port

            # ── LSTM buffer ────────────────────────────────────────
            # Scale duration to match training (5s interval = 5_000_000 µs)
            duration_us = self.poll_interval * 1_000_000.0
            self.traffic_buffer[port].append([
                float(raw_fwd_pkts),
                float(raw_bwd_pkts),
                float(raw_fwd_bytes),
                float(raw_bwd_bytes),
                duration_us
            ])
            if len(self.traffic_buffer[port]) > self.time_steps:
                self.traffic_buffer[port].pop(0)

            if len(self.traffic_buffer[port]) < self.time_steps:
                self.logger.info(
                    f"⏳  Port {port} buffering "
                    f"({len(self.traffic_buffer[port])}/{self.time_steps})")
                continue

            # ── AI inference ───────────────────────────────────────
            scaled     = self.scaler.transform(self.traffic_buffer[port])
            lstm_input = np.array([scaled])
            confidence = float(
                self.model.predict(lstm_input, verbose=0)[0][0])

            # ── Decision tree ──────────────────────────────────────

            # 1. Hard volumetric override
            if raw_fwd_pkts > self.vol_threshold \
                    or raw_bwd_pkts > self.vol_threshold:
                self.alert_counts[port] += 1
                self.logger.error(
                    f"🔥  VOLUMETRIC FLOOD  Port {port} | "
                    f"FWD {raw_fwd_pkts:,}  BWD {raw_bwd_pkts:,} | "
                    f"AI {confidence:.2%} | Alert #{self.alert_counts[port]}")
                self._block_port(datapath, port)

            # 2. AI soft detection
            elif confidence > self.ai_threshold:
                self.alert_counts[port] += 1
                self.logger.warning(
                    f"🤖  AI ANOMALY  Port {port} | "
                    f"Confidence {confidence:.2%} | "
                    f"FWD {raw_fwd_pkts:,}  BWD {raw_bwd_pkts:,} | "
                    f"Alert #{self.alert_counts[port]}")
                self._block_port(datapath, port)

            # 3. All clear
            else:
                self.logger.info(
                    f"✅  Port {port} Normal. "
                    f"(Risk: {confidence:.2%} | "
                    f"FWD {raw_fwd_pkts:,}  BWD {raw_bwd_pkts:,})")

    # ──────────────────────────────────────────────────────────────
    #  Block entry point
    # ──────────────────────────────────────────────────────────────

    def _block_port(self, datapath, port_no):
        if port_no in self.blocked_ports:
            return      # already blocked — don't reinstall

        self.logger.error(
            f"🚨  BLOCKING Port {port_no} "
            f"on datapath {datapath.id} "
            f"(alert #{self.alert_counts[port_no]})")
        self._install_drop(datapath, port_no)
        self.blocked_ports[port_no] = time.time()
        self.consecutive_clean[port_no] = 0
        self.logger.error(
            f"✔️   Port {port_no} BLOCKED. "
            f"Auto-review in {self.unblock_after}s.")