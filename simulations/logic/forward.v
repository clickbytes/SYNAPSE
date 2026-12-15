module forward #(parameter R=4, B=128)(
    input wire clk,reset,in_valid,act_valid,allow_issue,sink,
    input wire [1023:0] payload,
    input wire [8*B-1:0] chunk,
    output wire [4095:0] vector_out,
    output wire in_ready,act_ready,issue,complete,collision,
    output reg [1679:0] forwarded,
    output reg high
);
    wire wr_bank,rd_bank,wr_part,rd_half,capture;
    wire [2:0] wr_lane,rd_lane;
    joined #(.R(R),.B(B)) controller(
        .clk(clk),.reset(reset),.in_valid(in_valid),.act_valid(act_valid),
        .allow_issue(allow_issue),.sink(sink),.chunk(chunk),.vector_out(vector_out),
        .in_ready(in_ready),.act_ready(act_ready),.issue(issue),.complete(complete),
        .wr_bank(wr_bank),.rd_bank(rd_bank),.wr_lane(wr_lane),.rd_lane(rd_lane),
        .wr_part(wr_part),.rd_half(rd_half),.capture(capture));
    wire [2:0] w = R==8 ? wr_lane : {wr_bank,wr_lane[1:0]};
    wire [2:0] r = R==8 ? rd_lane : {rd_bank,rd_lane[1:0]};
    wire [1679:0] block;
    wire write = in_valid && in_ready;
    assign collision = capture && write && w==r;
    packed_store #(.R(4)) storage(
        .clk(clk),.write(write),.wr_bank(w[2]),.wr_lane(w[1:0]),
        .rd_bank(r[2]),.rd_lane(r[1:0]),.wr_part(wr_part),
        .chunk(payload),.block(block));
    always @(posedge clk) if(capture) begin
        forwarded <= block;
        high <= rd_half;
    end
endmodule
