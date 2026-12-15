// One registered transfer. Drain and refill may share an edge.
module forward #(parameter R=8,B=64)(
    input wire clk,reset,in_valid,act_valid,allow_issue,sink,
    input wire [1023:0] payload,
    input wire [8*B-1:0] chunk,
    output wire [4095:0] vector_out,
    output wire in_ready,act_ready,issue,complete,collision,
    output wire [1679:0] forwarded,
    output wire high
);
    reg full;
    reg [1023:0] held;
    wire accept;
    assign in_ready = !reset && (!full || accept);
    always @(posedge clk) begin
        if(reset) full <= 0;
        else if(in_ready) full <= in_valid;
        if(in_ready && in_valid) held <= payload;
    end
    backend #(.R(R),.B(B)) core(
        .clk(clk),.reset(reset),.in_valid(full),.act_valid(act_valid),
        .allow_issue(allow_issue),.sink(sink),.payload(held),.chunk(chunk),
        .vector_out(vector_out),.in_ready(accept),.act_ready(act_ready),
        .issue(issue),.complete(complete),.collision(collision),
        .forwarded(forwarded),.high(high));
endmodule
